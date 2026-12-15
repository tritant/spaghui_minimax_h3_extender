"""SpaghUI services used by the original Extender code in place of ComfyUI's.

Only the ComfyUI touchpoints of the original sources are mapped here:
execution context (interrupt, progress), devices and memory, the two-stream
H3 latent container, conditioning values, image resize, folders and LoRAs,
and the HTTP routes plus frontend events.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import gc
import inspect
import threading
import time

import torch

_CHECK = ContextVar('h3_extender_checkpoint', default=None)


# ---------------------------------------------------------------- execution

@contextmanager
def node_run(checkpoint):
    """Bind SpaghUI's cancellation checkpoint for one node execution."""
    token = _CHECK.set(checkpoint)
    try:
        yield
    finally:
        _CHECK.reset(token)


def forward_extender_logs():
    """Pass the Extender's INFO log lines on to SpaghUI's log (Studio Console and terminal).

    Each record is handed over when it is written, so SpaghUI's outputs added
    after this pack loaded (the terminal) receive it too.
    """
    import logging
    from studio_log import log as studio

    class Forward(logging.Handler):
        def emit(self, record):
            studio.handle(record)

    for name in ('minimax_h3_tail_from_latent', __package__.rsplit('.', 1)[0]):
        logger = logging.getLogger(name)
        logger.setLevel(logging.INFO)
        logger.propagate = False
        if not any(isinstance(h, Forward) or type(h).__name__ == 'Forward' for h in logger.handlers):
            logger.addHandler(Forward())


def checkpoint():
    """Return the active SpaghUI checkpoint callable (no-op outside a run)."""
    return _CHECK.get() or (lambda *args: None)


def throw_exception_if_processing_interrupted():
    check = _CHECK.get()
    if check is not None:
        check()


def report_progress(fraction):
    report = getattr(_CHECK.get(), 'report', None)
    if report is not None:
        report(max(0., min(1., float(fraction))))


class ProgressBar:
    """Progress for the running SpaghUI node; also honours cancellation."""

    def __init__(self, total, node_id=None):
        self.total = max(1, int(total))
        self.current = 0

    def update_absolute(self, value, total=None, preview=None):
        if total is not None:
            self.total = max(1, int(total))
        self.current = max(0, min(int(value), self.total))
        report_progress(self.current / self.total)
        throw_exception_if_processing_interrupted()

    def update(self, value):
        self.update_absolute(self.current + int(value))


PROGRESS_BAR_ENABLED = True


def runtime():
    from diffusion import qwen_runtime
    return qwen_runtime()


def get_torch_device():
    return torch.device(runtime().memory.device)


def intermediate_device():
    return torch.device('cpu')


def soft_empty_cache(*args, **kwargs):
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def unload_all_models():
    """Release every model SpaghUI's runtime keeps resident (ComfyUI's unload_all_models)."""
    from diffusion.minimax_h3.backend import clear_other_models
    clear_other_models(runtime())
    soft_empty_cache()


class _FolderPaths:
    """``folder_paths`` lookups on SpaghUI's model folders (data/model_paths.json included)."""

    @staticmethod
    def get_folder_paths(kind):
        from model_paths import roots
        return [str(path) for path in roots(kind)]

    @staticmethod
    def get_filename_list(kind):
        from model_paths import roots
        names = []
        for root in roots(kind):
            if root.is_dir():
                names += [path.relative_to(root).as_posix() for path in root.rglob('*.safetensors') if path.is_file()]
        return names

    @staticmethod
    def get_full_path(kind, name):
        from model_paths import resolve_model
        path = resolve_model(kind, name)
        return str(path) if path.is_file() else None


folder_paths = _FolderPaths()


# ------------------------------------------------------------------- values

class AVSamples:
    """The H3 joint latent: video [B,24,T,H,W] and audio [B,32,2,T]."""
    is_nested = True

    def __init__(self, tensors):
        self.tensors = list(tensors)

    def unbind(self):
        return list(self.tensors)

    @property
    def dtype(self):
        return self.tensors[0].dtype

    @property
    def device(self):
        return self.tensors[0].device

    def to(self, *args, **kwargs):
        return AVSamples(t.to(*args, **kwargs) for t in self.tensors)

    def clone(self):
        return AVSamples(t.clone() for t in self.tensors)


def conditioning_set_values(conditioning, values=None, append=False):
    """Copy [[embeddings, options]] entries with updated options."""
    result = []
    for embeddings, options in conditioning:
        options = dict(options)
        for key, value in (values or {}).items():
            if append and key in options:
                options[key] = options[key] + value
            else:
                options[key] = value
        result.append([embeddings, options])
    return result


def common_upscale(samples, width, height, upscale_method, crop):
    """Resize [B,C,H,W] images, with optional center crop to the target ratio."""
    import torch.nn.functional as F
    if crop == 'center':
        old_h, old_w = samples.shape[-2:]
        old_aspect, new_aspect = old_w / old_h, width / height
        x = y = 0
        if old_aspect > new_aspect:
            x = round((old_w - old_w * (new_aspect / old_aspect)) / 2)
        elif old_aspect < new_aspect:
            y = round((old_h - old_h * (old_aspect / new_aspect)) / 2)
        samples = samples.narrow(-2, y, old_h - 2 * y).narrow(-1, x, old_w - 2 * x)
    if upscale_method == 'lanczos':
        import numpy as np
        from PIL import Image
        out = []
        for image in samples.movedim(1, -1).float().cpu().clamp(0, 1):
            array = (image.numpy() * 255).round().astype(np.uint8)
            mode = 'RGB' if array.shape[-1] == 3 else None
            pil = Image.fromarray(array if mode else array[..., 0], mode)
            resized = np.asarray(pil.resize((width, height), Image.Resampling.LANCZOS), dtype=np.float32) / 255
            out.append(torch.from_numpy(resized if resized.ndim == 3 else resized[..., None]))
        return torch.stack(out).movedim(-1, 1).to(samples.device, samples.dtype)
    mode = {'nearest-exact': 'nearest-exact', 'bilinear': 'bilinear', 'area': 'area', 'bicubic': 'bicubic'}.get(upscale_method, 'bilinear')
    kwargs = {'antialias': True} if mode in ('bilinear', 'bicubic') else {}
    if mode in ('bilinear', 'bicubic'):
        kwargs['align_corners'] = False
    return F.interpolate(samples, size=(height, width), mode=mode, **kwargs)


def load_torch_file(path, safe_load=True, return_metadata=False):
    from safetensors import safe_open
    from safetensors.torch import load_file
    path = str(path)
    if not path.lower().endswith('.safetensors'):
        raise ValueError('Only .safetensors files are supported.')
    tensors = load_file(path, device='cpu')
    if not return_metadata:
        return tensors
    with safe_open(path, framework='pt') as handle:
        return tensors, handle.metadata()


# ------------------------------------------------------------------ folders

def project_root():
    from app_paths import PROJECT_ROOT
    return Path(PROJECT_ROOT)


def models_dir():
    from diffusion.values import MODEL_ROOT
    return str(MODEL_ROOT)


def data_root():
    root = project_root() / 'data' / 'h3_extender'
    root.mkdir(parents=True, exist_ok=True)
    return root


def get_output_directory():
    # Final videos land in SpaghUI's own outputs folder.
    path = project_root() / 'data' / 'outputs' / 'MiniMax_H3_Extender'
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def get_temp_directory():
    path = data_root() / 'temp'
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def get_input_directory():
    path = data_root() / 'input'
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def get_annotated_filepath(name):
    path = Path(str(name).replace(' [input]', '').replace(' [output]', '').replace(' [temp]', ''))
    return str(path if path.is_absolute() else Path(get_input_directory()) / path)


def lora_root():
    from diffusion.values import MODEL_ROOT
    return Path(MODEL_ROOT) / 'loras'


def lora_names():
    root = lora_root()
    if not root.is_dir():
        return []
    return sorted(p.relative_to(root).as_posix() for p in root.rglob('*.safetensors') if p.is_file())


def lora_full_path(name):
    from nodes.model_only_lora_stack.files import lora_path
    return str(lora_path(name))


# -------------------------------------------------------- routes and events

_WORKFLOW = ContextVar('h3_extender_workflow', default=None)


class EventLog:
    """Server-to-browser events (the former PromptServer.send_sync websocket),
    read by the web adapter with short polls."""
    MAX_EVENTS = 512

    def __init__(self):
        self.lock = threading.Lock()
        self.events = []
        self.sequence = 0
        self.session = '%x' % time.time_ns()

    def publish(self, event, data):
        import json
        workflow = _WORKFLOW.get()
        if isinstance(data, dict) and workflow:
            data = {**data, 'spaghui_workflow_id': workflow}
        try:
            payload = json.loads(json.dumps(data, default=str))
        except (TypeError, ValueError):
            payload = {'unserializable': True}
        with self.lock:
            self.sequence += 1
            self.events.append({'seq': self.sequence, 'type': str(event), 'detail': payload})
            del self.events[:-self.MAX_EVENTS]

    def read(self, after):
        with self.lock:
            first = self.events[0]['seq'] if self.events else self.sequence + 1
            return {'session': self.session, 'sequence': self.sequence,
                    'lost': after + 1 < first and after < self.sequence and after != -1,
                    'events': [e for e in self.events if e['seq'] > after] if after >= 0 else []}


EVENTS = EventLog()


@contextmanager
def workflow_scope(workflow_id):
    token = _WORKFLOW.set(workflow_id)
    try:
        yield
    finally:
        _WORKFLOW.reset(token)


class _Part:
    def __init__(self, name, filename, data):
        self.name, self.filename, self._data, self._pos = name, filename, data, 0

    async def read_chunk(self, size=65536):
        chunk = self._data[self._pos:self._pos + size]
        self._pos += len(chunk)
        return chunk

    async def read(self, decode=False):
        chunk = self._data[self._pos:]
        self._pos = len(self._data)
        return chunk

    async def text(self):
        return (await self.read()).decode('utf-8')


class _FilePart(_Part):
    """A multipart file part backed by a reassembled transfer file (no RAM copy)."""

    def __init__(self, name, filename, path):
        self.name, self.filename, self._path = name, filename, Path(path) if path else None
        self._handle = None

    def _file(self):
        if self._handle is None and self._path is not None and self._path.is_file():
            self._handle = self._path.open('rb')
        return self._handle

    async def read_chunk(self, size=65536):
        handle = self._file()
        return handle.read(size) if handle else b''

    async def read(self, decode=False):
        handle = self._file()
        return handle.read() if handle else b''

    def close(self):
        if self._handle is not None:
            self._handle.close()
            self._handle = None


class _Multipart:
    def __init__(self, parts):
        self._parts = list(parts)

    async def next(self):
        return self._parts.pop(0) if self._parts else None


def _multipart_parts(body, content_type):
    import re
    found = re.search(r'boundary="?([^";]+)"?', content_type or '')
    if not found:
        raise ValueError('Expected a multipart/form-data request.')
    boundary = b'--' + found.group(1).encode('latin-1')
    parts = []
    for chunk in body.split(boundary)[1:]:
        if chunk.startswith(b'--'):
            break
        head, _, data = chunk.lstrip(b'\r\n').partition(b'\r\n\r\n')
        if data.endswith(b'\r\n'):
            data = data[:-2]
        disposition = head.decode('utf-8', 'replace')
        name = re.search(r'name="([^"]*)"', disposition)
        filename = re.search(r'filename="([^"]*)"', disposition)
        parts.append(_Part(name.group(1) if name else None, filename.group(1) if filename else None, data))
    return parts


TRANSFER_CHUNK = 32 * 2 ** 20
TRANSFER_MAX = 256 * 2 ** 30


def _transfer_root():
    root = data_root() / 'temp' / 'transfers'
    root.mkdir(parents=True, exist_ok=True)
    return root


def _transfer_path(transfer_id):
    import re
    if not re.fullmatch(r'[a-f0-9]{32}', str(transfer_id)):
        raise ValueError('Invalid transfer id.')
    return _transfer_root() / f'{transfer_id}.part'


def _transfer_request(request):
    """Multipart reader for a request whose files were sent first in chunks.

    SpaghUI refuses request bodies above 160 MiB; the web adapter uploads larger
    form files to /h3_extender/__transfer, then sends the form itself as JSON.
    """
    import json
    payload = json.loads(request._body.decode('utf-8'))
    parts = [_Part(str(name), None, str(value).encode('utf-8')) for name, value in payload.get('fields') or []]
    paths = []
    for name, filename, transfer_id, size in payload.get('files') or []:
        path = _transfer_path(transfer_id)
        if path.exists() and path.stat().st_size != int(size):
            raise ValueError('Incomplete upload.')
        paths.append(path)
        parts.append(_FilePart(str(name), str(filename), path if int(size) else None))
    return _Multipart(parts), parts, paths


def _make_routes():
    from node_extensions import Routes

    class PackRoutes(Routes):
        """SpaghUI routes plus the aiohttp request features the original handlers use."""

        def match(self, method, path):
            found = super().match(method, path)
            if not found:
                return None
            callback, info = found

            def call(request):
                if request.headers.get('X-H3-Transfer') == '1':
                    reader, parts, paths = _transfer_request(request)

                    async def multipart():
                        return reader
                    request.multipart = multipart

                    async def run():
                        try:
                            result = callback(request)
                            if inspect.isawaitable(result):
                                result = await result
                            return result
                        finally:
                            for part in parts:
                                if isinstance(part, _FilePart):
                                    part.close()
                            for path in paths:
                                path.unlink(missing_ok=True)
                    return run()
                if not hasattr(request, 'multipart'):
                    async def multipart():
                        return _Multipart(_multipart_parts(request._body, request.headers.get('Content-Type', '')))
                    request.multipart = multipart
                return callback(request)
            return call, info
    return PackRoutes()


_SPOOLS = []


def _release_spools():
    """Close and delete earlier streamed replies (already sent)."""
    for item in list(_SPOOLS):
        mapped, handle, name = item
        try:
            if mapped is not None:
                mapped.close()
            handle.close()
            Path(name).unlink(missing_ok=True)
            _SPOOLS.remove(item)
        except (OSError, BufferError):
            pass


def _web():
    from node_extensions import Response, web as native

    class StreamResponse(Response):
        """Streamed reply: chunks spool to a temporary file that is then sent from a
        memory map, so multi-GB project files never sit in RAM."""

        def __init__(self, *, status=200, headers=None, **kwargs):
            headers = {k: v for k, v in dict(headers or {}).items() if k.lower() != 'content-length'}
            content_type = headers.pop('Content-Type', 'application/octet-stream')
            super().__init__(b'', status, content_type, headers)
            self._spool = None

        async def prepare(self, request):
            _release_spools()
            import tempfile
            self._spool = tempfile.NamedTemporaryFile(prefix='stream_', suffix='.bin', dir=_transfer_root(), delete=False)
            return self

        async def write(self, data):
            self._spool.write(data)

        async def write_eof(self, data=b''):
            import mmap
            if data:
                self._spool.write(data)
            self._spool.flush()
            size = self._spool.tell()
            self._spool.close()
            handle = open(self._spool.name, 'rb')
            mapped = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) if size else None
            _SPOOLS.append((mapped, handle, self._spool.name))
            self.body = mapped if mapped is not None else b''

    class web(native):
        pass
    web.StreamResponse = StreamResponse
    return web


web = _web()


ROUTES = _make_routes()


@ROUTES.get('/h3_extender/__events')
async def _poll_events(request):
    from node_extensions import web
    try:
        after = int(request.query.get('after', '-1'))
    except ValueError:
        after = -1
    return web.json_response(EVENTS.read(after))


# Filled by the node declarations: ComfyUI class name -> /object_info entry.
OBJECT_INFO = {}


@ROUTES.get('/h3_extender/__object_info')
async def _object_info(request):
    from node_extensions import web
    return web.json_response(OBJECT_INFO)


@ROUTES.get('/h3_extender/view')
async def _view(request):
    """ComfyUI /view equivalent for the Extender's temp/output media."""
    from node_extensions import web
    kind = request.query.get('type', 'output')
    roots = {'temp': get_temp_directory(), 'output': get_output_directory(), 'input': get_input_directory()}
    if kind not in roots:
        return web.json_response({'error': 'Invalid type.'}, status=400)
    root = Path(roots[kind]).resolve()
    target = (root / request.query.get('subfolder', '') / request.query.get('filename', '')).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        return web.json_response({'error': 'File not found.'}, status=404)
    return _ranged_file(target, request.headers.get('Range'))


# Largest part of a file sent for an open range ("bytes=N-"): the browser asks for the next
# part as it plays, so a long video is never read into memory at once.
RANGE_CHUNK = 8 * 1024 * 1024


def _ranged_file(path, header):
    """A file response with byte ranges (206), as ComfyUI's aiohttp FileResponse.

    Without them the browser cannot seek in a video: jumping to a time, or keeping the
    position when the preview switches source, restarts it from the beginning.
    """
    import mimetypes
    import re
    from node_extensions import web
    content_type = mimetypes.guess_type(str(path))[0] or 'application/octet-stream'
    total = path.stat().st_size
    if not header:
        return web.Response(body=path.read_bytes(), content_type=content_type, headers={'Accept-Ranges': 'bytes'})
    match = re.fullmatch(r'bytes=(\d{0,16})-(\d{0,16})', header.strip())
    if not match or not (match[1] or match[2]):
        return web.Response(body=b'', status=416, content_type=content_type, headers={'Content-Range': f'bytes */{total}'})
    if match[1]:
        start = int(match[1])
        end = min(total - 1, int(match[2])) if match[2] else min(total - 1, start + RANGE_CHUNK - 1)
    else:
        start, end = max(0, total - int(match[2])), total - 1
    if not 0 <= start <= end < total:
        return web.Response(body=b'', status=416, content_type=content_type, headers={'Content-Range': f'bytes */{total}'})
    with path.open('rb') as handle:
        handle.seek(start)
        body = handle.read(end - start + 1)
    return web.Response(body=body, status=206, content_type=content_type,
                        headers={'Accept-Ranges': 'bytes', 'Content-Range': f'bytes {start}-{end}/{total}'})


class _Server:
    """Routes and frontend events, under the names the original code uses."""
    client_id = None
    routes = ROUTES

    @staticmethod
    def send_sync(event, data, sid=None):
        EVENTS.publish(event, data)


class PromptServer:
    instance = _Server()


def resample(waveform, source_rate, target_rate):
    """Resample [..., samples] audio with a polyphase filter (scipy)."""
    from math import gcd
    from scipy.signal import resample_poly
    source_rate, target_rate = int(source_rate), int(target_rate)
    if source_rate == target_rate:
        return waveform
    g = gcd(source_rate, target_rate)
    out = resample_poly(waveform.detach().float().cpu().numpy(), target_rate // g, source_rate // g, axis=-1)
    return torch.from_numpy(out.astype('float32', copy=False)).to(waveform.device)


# ------------------------------------------------------- small extra models

class OffloadedModel:
    """A plain torch module kept on CPU and moved to the GPU only while used."""

    def __init__(self, model, load_device=None, offload_device=None):
        self.model = model
        self.load_device = load_device
        self.offload_device = offload_device or torch.device('cpu')

    def unpatch_model(self, device_to=None):
        self.model.to(device_to or self.offload_device)


def load_models_gpu(models, memory_required=0, force_full_load=True, **kwargs):
    """Free SpaghUI's resident models, then move these modules to the device."""
    runtime().release()
    soft_empty_cache()
    for item in models:
        item.model.to(item.load_device or get_torch_device())


def unload_model_and_clones(item, **kwargs):
    item.model.to(item.offload_device)


@ROUTES.post('/h3_extender/__transfer')
async def _transfer_chunk(request):
    """Write one chunk (at most 32 MiB) of a large form file at its offset."""
    path = _transfer_path(request.query.get('id', ''))
    offset = int(request.query.get('offset', '-1'))
    chunk = request._body
    if offset < 0 or len(chunk) > TRANSFER_CHUNK or offset + len(chunk) > TRANSFER_MAX:
        raise ValueError('Invalid upload chunk.')
    if offset == 0:
        # Forget transfers abandoned for more than a day.
        for stale in _transfer_root().glob('*'):
            try:
                if time.time() - stale.stat().st_mtime > 86400:
                    stale.unlink()
            except OSError:
                pass
    elif not path.exists() or path.stat().st_size != offset:
        raise ValueError('Upload chunks must arrive in order.')
    with path.open('r+b' if path.exists() else 'wb') as handle:
        handle.seek(offset)
        handle.write(chunk)
    return web.json_response({'received': offset + len(chunk)})
