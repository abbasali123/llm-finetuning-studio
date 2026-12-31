import { useCallback, useEffect, useState } from "react";
import { api, getApiKey, setApiKey } from "./api";
import { Compare } from "./pages/Compare";
import { Datasets } from "./pages/Datasets";
import { Models } from "./pages/Models";
import { NewRun } from "./pages/NewRun";
import { RunDetail } from "./pages/RunDetail";
import { Runs } from "./pages/Runs";
import type { AppConfig } from "./types";
import { parseRoute } from "./utils";

const NAV: [string, string, string][] = [
  ["runs", "#/", "Experiments"],
  ["new", "#/new", "New run"],
  ["datasets", "#/datasets", "Datasets"],
  ["models", "#/models", "Model registry"],
];

export default function App() {
  const [route, setRoute] = useState(() => parseRoute(window.location.hash));
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [needsKey, setNeedsKey] = useState(false);
  const [key, setKey] = useState(getApiKey());
  const [selected, setSelected] = useState<number[]>([]);

  useEffect(() => {
    const on = () => setRoute(parseRoute(window.location.hash));
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  const load = useCallback(() => {
    api.config().then((c) => { setConfig(c); setNeedsKey(false); }).catch((e: { status?: number }) => setNeedsKey(e.status === 401));
  }, []);
  useEffect(load, [load]);

  const active = route.name === "run" || route.name === "compare" ? "runs" : route.name;
  return (
    <div className="shell">
      <aside className="sidebar">
        <a className="brand" href="#/"><span className="logo">⚙</span> Fine-Tuning Studio</a>
        <nav aria-label="Main">
          {NAV.map(([name, href, label]) => <a key={name} href={href} className={active === name ? "nav active" : "nav"}>{label}</a>)}
        </nav>
        <details className="settings">
          <summary>Settings</summary>
          <label htmlFor="apikey">API key</label>
          <input id="apikey" type="password" value={key} placeholder={config?.auth_required ? "required" : "optional"} onChange={(e) => setKey(e.target.value)} />
          <button className="btn small" onClick={() => { setApiKey(key); load(); }}>Save</button>
          {config && <p className="muted small">Hub push: {config.hub_enabled ? "enabled" : "dry-run only"}. MLflow: {config.mlflow ? "on" : "off"}. Up to {config.max_concurrent_jobs} job(s) at once.</p>}
        </details>
      </aside>
      <main className="main" key={`${route.name}${route.id ?? ""}`}>
        {needsKey ? <p className="error">This server requires an API key. Enter it under Settings.</p> : (
          route.name === "run" ? <RunDetail id={route.id!} /> :
          route.name === "new" ? <NewRun config={config} /> :
          route.name === "datasets" ? <Datasets /> :
          route.name === "models" ? <Models /> :
          route.name === "compare" ? <Compare ids={selected} /> : <Runs selected={selected} onSelect={setSelected} />
        )}
      </main>
    </div>
  );
}
