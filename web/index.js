// SpaghUI web entry shared by every node of this pack.
// The original Extender scripts run unchanged on a small adapter (./spaghui/) that
// provides the ComfyUI app/api and LiteGraph node objects on top of SpaghUI's render API.
// SpaghUI serves this file once per node type (/nodes/<kind>/web/...): always load the
// adapter and the scripts from one canonical URL so every node shares one runtime.
const BASE = "/nodes/h3_extender/web/";
const SCRIPTS = ["extender.js", "live_preview.js", "prompt_bridge.js", "reference_bridge.js"];
const runtime = await import(`${BASE}spaghui/app.js`);
const boot = (globalThis.__h3ExtenderBoot ??= (async () => {
  const info = await fetch("/h3_extender/__object_info", { cache: "no-store" }).then(response => response.json());
  await runtime.start(info, SCRIPTS.map(script => BASE + script));
  return info;
})());
const objectInfo = await boot;

export function render(panel, ctx) {
  const info = Object.values(objectInfo).find(item => item.spaghui_kind === ctx.type);
  if (!info) throw new Error(`Unknown MiniMax H3 Extender node: ${ctx.type}`);
  runtime.render(panel, ctx, info);
}
