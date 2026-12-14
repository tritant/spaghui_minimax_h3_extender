"""SpaghUI node declarations built from the original node classes.

Widgets and sockets come straight from each class's INPUT_TYPES, so the
original definitions stay the single source of truth. Values are converted at
the boundary; the original FUNCTION runs unchanged.
"""
import re

from . import values
from .models import as_model, as_text_encoder, as_vae
from .services import EVENTS, OBJECT_INFO, node_run, workflow_scope

STATE_FIELD = '__comfy_state'
KIND_TO_CLASS = {}

# Original socket type -> SpaghUI port type.
PORT_TYPES = {
    'MODEL': 'diffusion_model', 'CLIP': 'text_encoder', 'VAE': 'vae', 'LATENT': 'latent',
    'IMAGE': 'image', 'AUDIO': 'audio', 'VIDEO': 'video', 'CONDITIONING': 'conditioning',
    'STRING': 'text', 'INT': 'number', 'FLOAT': 'number', 'BOOLEAN': 'boolean',
    'H3_MOTION_DISK_CACHE': 'h3_extender_cache', 'H3_PROMPT_PACK': 'h3_prompt_pack',
    'H3_REF_PACK': 'h3_ref_pack', 'SIGMAS': 'sigmas',
}
FIELD_KINDS = {'STRING': 'text', 'INT': 'number', 'FLOAT': 'number', 'BOOLEAN': 'boolean'}


def _field(kind, options, label):
    if isinstance(kind, (list, tuple)):
        return {'kind': 'select', 'label': label, 'default': options.get('default', kind[0]),
                'options': [(item, str(item)) for item in kind], 'optional': False}
    spec = {'kind': FIELD_KINDS[kind], 'label': label, 'default': options.get('default', '' if kind == 'STRING' else 0),
            'optional': False}
    if kind == 'STRING':
        spec.update(multiline=bool(options.get('multiline')), maximumLength=4 * 1024 * 1024)
    if kind in ('INT', 'FLOAT'):
        spec.update(minimum=options.get('min'), maximum=options.get('max'),
                    step=1 if kind == 'INT' else options.get('step', 0.01))
    return spec


def _convert_input(kind, value, key, vae_kinds):
    if value is None:
        return None
    if kind == 'MODEL':
        return as_model(value)
    if kind == 'CLIP':
        return as_text_encoder(value)
    if kind == 'VAE':
        return as_vae(value, vae_kinds.get(key, 'video'))
    if kind == 'LATENT':
        return values.latent_to_dict(value)
    if kind == 'IMAGE':
        return values.image_to_tensor(value)
    if kind == 'AUDIO':
        return values.audio_to_dict(value)
    if kind == 'VIDEO':
        return values.video_file(value)
    if kind == 'INT':
        return int(value)
    if kind == 'FLOAT':
        return float(value)
    if kind == 'STRING':
        return str(value)
    return value


def _convert_output(kind, value):
    if kind == 'LATENT':
        return values.dict_to_latent(value)
    if kind == 'IMAGE':
        return values.tensor_to_images(value)
    if kind == 'AUDIO':
        return values.dict_to_audio(value)
    if kind == 'INT':
        return int(value)
    if kind == 'FLOAT':
        return float(value)
    if kind == 'STRING':
        return str(value)
    return value


def declare(kind, cls, name, *, category='MiniMax H3', icon='▶', description='', hidden=(), labels=None,
            vae_kinds=None, dynamic_port_pattern=None, video_inputs=None, outputs_hidden=(), prepare=None,
            volatile=True, compact_dynamic_ports=False):
    """Build a SpaghUI Node running ``cls().FUNCTION`` on converted values.

    ``video_inputs`` maps an IMAGE socket that SpaghUI fills with a video to
    its (fps socket, audio socket) partners in the original signature.
    """
    from nodes import Node
    schema = cls.INPUT_TYPES()
    required, optional = schema.get('required', {}), schema.get('optional', {})
    hidden_inputs = schema.get('hidden', {})
    labels = labels or {}
    vae_kinds = vae_kinds or {}
    video_inputs = video_inputs or {}
    partner_keys = {k for pair in video_inputs.values() for k in pair if k}
    fields, ports, port_types, optional_ports, lazy_ports, kinds = {}, [], {}, set(), set(), {}
    accepted = {}
    for section in (required, optional):
        for key, spec in section.items():
            if key in hidden or key in partner_keys:
                continue
            socket_type = spec[0]
            options = spec[1] if len(spec) > 1 else {}
            label = labels.get(key, key.replace('_', ' ').capitalize())
            kinds[key] = socket_type
            socket = not isinstance(socket_type, (list, tuple)) and (socket_type not in FIELD_KINDS or options.get('forceInput'))
            if socket:
                ports.append((key, label))
                port_types[key] = 'video' if key in video_inputs else PORT_TYPES.get(socket_type, socket_type.lower())
                if section is optional:
                    optional_ports.add(key)
                if options.get('lazy'):
                    lazy_ports.add(key)
            else:
                fields[key] = _field(socket_type, options, label)
    names = getattr(cls, 'RETURN_NAMES', None) or tuple(t.lower() for t in cls.RETURN_TYPES)
    outputs = [(n, t) for n, t in zip(names, cls.RETURN_TYPES) if n not in outputs_hidden]
    output_keys = tuple(n for n, _ in outputs)
    # Browser-side node state (LiteGraph properties and widget extras) for the web adapter.
    fields[STATE_FIELD] = {'kind': 'text', 'label': 'Node state', 'default': '', 'optional': False,
                           'hidden': True, 'maximumLength': None}
    # SpaghUI closes gaps only in a list of optional sockets: a required first socket of the
    # list (prompt_1) is optional for SpaghUI, and the node still asks for it when it runs.
    required_listed = set()
    if compact_dynamic_ports and dynamic_port_pattern:
        listed = re.compile(dynamic_port_pattern.replace('(?<', '(?P<'))
        required_listed = {key for key, _ in ports if listed.match(key) and key not in optional_ports}
        optional_ports |= required_listed
    comfy_class = cls.__name__
    KIND_TO_CLASS[kind] = comfy_class
    OBJECT_INFO[comfy_class] = _object_info(kind, cls, comfy_class, name, category, description, schema, hidden,
                                            partner_keys, output_keys, names, video_inputs)

    def process(params, *linked, node_context=None, checkpoint=None):
        args = {}
        inputs = dict(zip((key for key, _ in ports), linked, strict=True))
        for key in sorted(required_listed):
            if inputs.get(key) is None:
                raise ValueError(f'{name}: connect {dict(ports)[key]}.')
        lazy = {key: inputs.pop(key) for key in list(inputs) if key in lazy_ports}
        for key, spec in fields.items():
            if key != STATE_FIELD:
                args[key] = params.get(key, spec['default'])
        if prepare:
            args = prepare(args)
        if lazy:
            # The original lazy check decides which checkpoint(s) to evaluate.
            needed = cls.check_lazy_status(**{**args, **{k: None for k in lazy}}) if hasattr(cls, 'check_lazy_status') else list(lazy)
            for key, thunk in lazy.items():
                inputs[key] = thunk() if key in (needed or ()) and callable(thunk) else (None if callable(thunk) else thunk)
        node_id, workflow_id = node_identity(node_context)
        with workflow_scope(workflow_id), node_run(checkpoint):
          EVENTS.publish('executing', {'node': node_id, 'display_node': node_id})
          try:
            for key, value in inputs.items():
                if key in video_inputs and value is not None:
                    fps_key, audio_key = video_inputs[key]
                    frames, fps, audio = values.video_frames(value)
                    args[key] = frames
                    if fps_key:
                        args[fps_key] = fps
                    if audio_key and audio is not None and audio_key not in args:
                        args[audio_key] = audio
                    continue
                converted = _convert_input(kinds[key], value, key, vae_kinds)
                if converted is not None:
                    args[key] = converted
            if 'unique_id' in hidden_inputs:
                args['unique_id'] = node_id
            workflow = _workflow()
            if 'prompt' in hidden_inputs:
                args['prompt'] = comfy_prompt(workflow)
            if 'extra_pnginfo' in hidden_inputs:
                args['extra_pnginfo'] = {'workflow': workflow} if workflow is not None else {}
            result = getattr(cls(), cls.FUNCTION)(**args)
            ui = {}
            if isinstance(result, dict):
                ui = result.get('ui') or {}
                result = result.get('result', ())
            if ui:
                EVENTS.publish('executed', {'node': node_id, 'display_node': node_id, 'output': ui})
            EVENTS.publish('execution_success', {'node': node_id, 'scope': 'node'})
          except BaseException as exc:
            from execution import RunStopped
            interrupted = isinstance(exc, (RunStopped, KeyboardInterrupt))
            EVENTS.publish('execution_interrupted' if interrupted else 'execution_error',
                           {'node_id': node_id, 'exception_message': str(exc)})
            raise
          finally:
            # End of the node: hand the idle CUDA cache back (models are already parked).
            from .services import soft_empty_cache
            soft_empty_cache()
        if node_context is not None:
            node_context.params = {key: params.get(key, spec['default']) for key, spec in fields.items()}
            node_context.save(ui)
        by_name = dict(zip(names, zip(cls.RETURN_TYPES, result or ())))
        return {key: _convert_output(*by_name[key]) for key in output_keys if key in by_name}

    return Node(name, icon, category, process, ports=tuple(ports), fields=fields,
                outputs=tuple((key, labels.get(key, key.replace('_', ' ').capitalize())) for key in output_keys),
                port_types=port_types, accepted_port_types=accepted,
                output_types={n: PORT_TYPES.get(t, t.lower()) for n, t in outputs},
                optional_ports=frozenset(optional_ports), lazy_ports=frozenset(lazy_ports),
                description=description, uses_checkpoint=True, uses_node_context=True, volatile=volatile,
                dynamic_port_pattern=dynamic_port_pattern, terminal=False,
                # ComfyUI runs OUTPUT_NODE classes on every queue; in SpaghUI that is a run target.
                run_target=bool(getattr(cls, 'OUTPUT_NODE', False)),
                # An ordered list: unplugging a cable in the middle closes the gap (prompt_3 becomes prompt_2).
                **({'compact_dynamic_ports': True} if compact_dynamic_ports else {}))


def node_identity(node_context):
    """(graph node id, workflow cache id) — the browser's node.id and graph scope."""
    if node_context is None:
        return 'h3_extender', None
    parts = node_context.url.split('/', 4)
    return parts[4], parts[3]


def _workflow():
    try:
        import media_files
        workflow = media_files.embedded_workflow()
        workflow = workflow() if callable(workflow) else workflow
    except Exception:
        return None
    return workflow if isinstance(workflow, dict) else None


def comfy_prompt(workflow):
    """The running SpaghUI workflow as a ComfyUI API prompt (class_type, inputs, links)."""
    if not isinstance(workflow, dict):
        return {}
    nodes = workflow.get('nodes', [])
    prompt = {}
    for node in nodes:
        kind = node.get('type')
        info = OBJECT_INFO.get(KIND_TO_CLASS.get(kind, ''), None)
        inputs = {k: v for k, v in (node.get('params') or {}).items() if k != STATE_FIELD}
        for port, reference in (node.get('inputs') or {}).items():
            if isinstance(reference, str):
                source, output = reference, 'out'
            elif isinstance(reference, dict):
                source, output = reference.get('node'), reference.get('port', 'out')
            else:
                continue
            source_node = next((n for n in nodes if n.get('id') == source), None)
            source_info = OBJECT_INFO.get(KIND_TO_CLASS.get(source_node.get('type'), ''), None) if source_node else None
            keys = source_info.get('spaghui_outputs', []) if source_info else []
            inputs[port] = [str(source), keys.index(output) if output in keys else 0]
        prompt[str(node.get('id'))] = {'class_type': info['name'] if info else kind, 'inputs': inputs}
    return prompt


def _object_info(kind, cls, comfy_class, name, category, description, schema, hidden, partner_keys, output_keys, names,
                 video_inputs):
    import json

    def jsonable(value):
        try:
            json.dumps(value)
            return value
        except TypeError:
            return str(value)
    sections = {}
    for section in ('required', 'optional'):
        entries = {}
        for key, spec in (schema.get(section) or {}).items():
            if key in hidden or key in partner_keys:
                continue
            socket_type = spec[0]
            options = {k: jsonable(v) for k, v in (spec[1] if len(spec) > 1 else {}).items()}
            if key in video_inputs:
                socket_type = 'VIDEO'
            entries[key] = [list(socket_type) if isinstance(socket_type, (list, tuple)) else socket_type, options]
        sections[section] = entries
    sections['hidden'] = {k: v for k, v in (schema.get('hidden') or {}).items()}
    return {
        'name': comfy_class, 'display_name': name, 'category': category, 'description': description,
        'input': sections,
        'input_order': {s: list(sections[s]) for s in ('required', 'optional')},
        'output': [t for n, t in zip(names, cls.RETURN_TYPES) if n in output_keys],
        'output_name': [n for n in names if n in output_keys],
        'output_is_list': [False for n in names if n in output_keys],
        'output_node': bool(getattr(cls, 'OUTPUT_NODE', False)),
        'python_module': 'custom_nodes.spaghui_minimax_h3_extender',
        'spaghui_kind': kind, 'spaghui_outputs': list(output_keys),
        'spaghui_seed_controls': {}, 'spaghui_widget_ports': [],
    }
