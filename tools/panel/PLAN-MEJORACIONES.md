# Análisis / plan de mejoras — Panel ninfer (`tools/panel/`)

**Versión 2 — 2026-10-25.** Reemplaza a la v1 original. Análisis solo; no modifica código.

## Contexto

Revisión del panel solicitada por el usuario. Alcance: `server.py` (2125 líneas, ThreadingHTTPServer stdlib, ruteo manual if/else en do_GET/do_POST), `bench.py` (662, Runner AIPerf con subprocess argv-list + threads pump/watch), frontend ES modules sin bundler (~3231 líneas JS, estado global en `core.js`, Chart.js 4.4.3 vendido a mano), `config.toml` (tomllib), 7 tests autoejecutables sin framework.

Decisión del usuario: **robustez primero** sobre features nuevas; exposición = LAN de lab confiable (auth fuera de alcance, fixes de seguridad baratos sí entran). Restricciones: sin dependencias nuevas, tests `python3 test_X.py`, i18n estándar inglés.

Desde la v1 se implementaron 2 fixes **sin commitear**: `boot().catch()` (`boot.js:116-119`) y delegación `data-act` en el modal HF (`convert.js:63,89` + check en `test_static.py:106-115`).

## Estado de los hallazgos de la v1

| # v1 | Hallazgo | Estado |
|---|---|---|
| 1 | `boot()` sin catch | ✅ Cerrado (no commitado) |
| 2 | Módulos JS con side effects | ⏸ Abierto, fuera de alcance (toca 12 archivos, no rompe nada hoy) |
| 3 | XSS / escapes | ✅ Cerrado — auditoría completa: TODO `innerHTML`/`insertAdjacentHTML` ya escapa (`requests.js:41-128`, `rank.js:47-83`, `probe.js:12-55`, `router.js:29-147`, `models.js:37-66`, `control.js:17-193`, `bench.js:140-290`, `convert.js:16-101`, `live.js:122-259`); handlers inline eliminados |
| 4 | Polling bench re-renderiza todo cada 5 s | ❌ ABIERTO → F1.5 |
| 5 | Chips color-only | ⚠ Parcial (texto contiguo casi siempre; falta `aria-label`) → F4.3 |
| 6 | Contraste `--dimmer` 2.7:1 | ❌ ABIERTO → F4.2 |
| 7 | Estado duplicado `state.search` | ❌ Hallazgo erróneo: no existe en el código |
| 8 | Modales no accesibles | ❌ ABIERTO → F4.1 |
| 9 | Sidenav sin colapso responsive | ❌ ABIERTO → F4.4 |
| 10 | `renderProbe` recarga Chart.js | ❌ Hallazgo erróneo: probe no usa Chart.js; las gráficas se crean una vez en `initCharts` (`live.js:11-25`) y mutan con `update('none')` |
| 11 | Búsqueda HF lenta | ✅ Cerrado: debounce 350 ms + mínimo 3 chars (`convert.js:301-306`), límite server-side 50 |

## Bugs NUEVOS (no conocidos en la v1)

### Frontend

| # | Bug | Dónde | Severidad |
|---|---|---|---|
| N1 | **Doble EventSource + polling muerto**: `boot.js:75` llama `connect()` siempre; `bench.js:360` vuelve a llamarlo (`state.live` arranca false) → 2 streams vivos para siempre, mensajes procesados en doble. Sub-bug: `state.live` nunca vuelve a false → tras la 1ª corrida el polling de 5 s de la tabla muere definitivamente | `boot.js:75,120`; `bench.js:360`; `core.js:4` | 🔴 funcional activo |
| N2 | Servidor caído: 3 `setInterval` sin backoff → `load()` de bench throws sin catch (unhandled rejection cada 5 s), banner cada 2 s, requests stale silencioso; falta estado "offline" global | `boot.js:120-122`; `bench.js:329`; `live.js:400-402`; `requests.js:28-29` | 🟡 |
| N3 | `btoa/atob` para data-* → `URIError` con repo HF acentuado (é/ü/ñ rompería `hfSearch`); el cambio a btoa introdujo un fallo que `esc()` no tenía | `convert.js:96-100,112-113,180-181,188,204,225` | 🟡 |
| N4 | `flash()` escapa el mensaje pero el handler SSE le pasa `<code>` intencional → texto literal en pantalla | `bench.js:397`; `core.js:49` | 🟢 |
| N5 | `fillFilter` reconstruye 4 selects cada 5 s → interrumpe dropdown abierto por el usuario | `bench.js:339-346` | 🟡 |
| N6 | i18n EN/ES mezclado a pesar del test heurístico: "buscando…", "Comparar", "Latencia p95", "drafteados", "cualquier spec/dataset", etc. | `convert.js:53,31`; `bench.js:38,64,343`; `requests.js:22` | 🟢 |

### Backend

| # | Bug | Dónde | Severidad |
|---|---|---|---|
| B1 | Race check-then-act en `ProbeJob.start` → 2 probes concurrentes, el 1º huérfano e ingobernable | `server.py:61-74` | 🔴 |
| B2 | **LFI**: `/api/convert/probe?path=` y `/api/convert/inspect?path=` aceptan cualquier ruta legible (corre como root); `llmprobe-{model}.json` sin sanitizar (model con `/` escribe fuera del dir) | `server.py:1228,481,68-69` | 🔴 (mitigado: LAN confiable) |
| B3 | Hijos inmortales: `start_new_session=True` en los 4 tipos de subprocess → si muere el panel, AIPerf/probe/convert/download siguen corriendo sin dueño | `bench.py:306`; `server.py:72,557,1092` | 🔴 |
| B4 | Sin watchdog de duración: AIPerf colgado = job `running` indefinidamente; solo stop manual | `server.py:1896-1913` | 🟡 |
| B5 | Stop: `ProcessLookupError`/`TimeoutExpired` sin atrapar; "stopped" lo pisa el thread watch al terminar | `bench.py:366-374`; `server.py:1916-1922` vs 1904 | 🟡 |
| B6 | `int()` desprotegidos → ValueError sin respuesta HTTP (conexión muere) | `server.py:1075,1616,1816-1817,1877-1879` | 🟡 |
| B7 | Body sin límite de tamaño + JSON roto → `{}` (DoS de memoria trivial, errores de validación engañosos) | `server.py:1942-1949` | 🟡 |
| B8 | Writes no atómicos (baselines, preset router) → crash a mitad = corrupto; lost update en saves concurrentes | `server.py:171-176,1487` | 🟡 |
| B9 | `Jobs` sin poda: dict crece sin límite y contamina `snapshot()` SSE | `server.py:100-113` | 🟡 |
| B10 | Sin manejo global de excepciones en do_GET/do_POST; logs inexistentes (`log_message` silenciado, nada va al SSE) | `server.py:1951,2017` | 🟡 |
| B11 | `/api/requests` y `/api/history` releen el jsonl entero en cada poll (O(archivo) cada 2 s) | `server.py:1566-1585,1602-1640` | 🟡 |
| B12 | config/help spawnean subprocess (hasta 30 s) por llamada | `server.py:343,789-800` | 🟢 |
| B13 | SSE: colas por cliente ilimitadas, sin máx de clientes, thread por conexión | `server.py:2072-2104` | 🟢 |
| B14 | `model` sin quote en URL de control; `Baselines.last` global → tasa cruzando modelos (alertas falsas); dataset no validado contra perfil; sin tope en concurrency/requests/output_tokens; recipe no validado | `server.py:1758,143,239-244,1857-1879,515-520` | 🟢 |
| B15 | Sin auth + `host 0.0.0.0` (aceptado: LAN confiable — documentar en README) | `config.toml:7` | ⚪ documentar |

### Tests / estructura

| # | Hallazgo | Detalle |
|---|---|---|
| T1 | `test_bench.py:28` rompe en máquinas sin venv AIPerf (assert duro, sin skip; `test_help_flags.py` sí degrada a SKIP) | patrón de skip disponible en `test_help_flags.py:56-59` |
| T2 | ~20 de 36 endpoints sin cobertura (todo el plano live/SSE/rank/probe/control/router/red-HF) | harness sin red ya existe en `test_static.py:17-60` |
| T3 | Cero documentación de cómo correr/testear el panel en el repo (ni README ni docs/ lo mencionan) | — |
| T4 | `package-lock.json` vacío huérfano en raíz; `config.toml` con paths absolutos de lab commiteados | limpieza |

## Propuesta de ejecución (para cuando se decida implementar)

**Patrones existentes a reutilizar:** detección de cambio antes de re-render (`js/requests.js:33-43`); `esc()` en atributos (`js/core.js:9-10`) para sustituir btoa/atob; cache con timestamp (`server.py:317-318`); degradación a SKIP (`test_help_flags.py:56-59`); harness `StaticHandler` (`test_static.py:17-60`); lock existente `ProbeJob._lock` (`server.py:54`).

| Fase | Contenido | Items |
|---|---|---|
| **F0** | Commitar lo ya hecho (boot catch, delegación convert.js, test_static) | verif: `python3 test_static.py` |
| **F1** | Bugs funcionales de frontend | N1 (borrar `state.live`, guard → `if(!state.job) load()`), N2 (`apiSafe()` en core.js con banner único), N3 (volver a `data-x="${esc(v)}"`), N4 (toast a texto plano; **no** añadir modo raw a flash), N5 (comparar valores antes de tocar selects), N6 (EN + extender lista `SPANISH` del test_i18n) |
| **F2** | Backend: sin caídas, sin corrupción, sin LFI | B1 (check+asignación bajo `_lock`), B2 (raíces permitidas + sanitizar model), B6 (`_to_int()` → 400), B7 (cap 1 MiB → 413), B5 (try/except en `Runner.stop` + flag stopped), B8 (`_atomic_write()` tmp+`os.replace` + lock de router), B10 (try/except global → 500 JSON + traceback a stderr) |
| **F3** | Recursos, rendimiento, ciclo de vida | B9 (poda >50 jobs), B4 (`max_run_seconds` en config), B3 (`API.shutdown()` killpg + SIGTERM/SIGINT + atexit; **mantener** `start_new_session`), B11 (lectura incremental por inode/offset), B12 (cache TTL 300 s), B13 (`deque(maxlen=100)` + máx 20 clientes), B14 (quote model, baselines por modelo) |
| **F4** | Accesibilidad e i18n | v1-8 (helper `wireModal`: role/aria/Escape/focus-trap/retorno de foco), v1-6 (`--dimmer` ≥4.5:1), v1-5 (`aria-label` en chips), v1-9 (sidenav → rail 64 px en <900 px, solo CSS) |
| **F5** | Tests, docs, limpieza | T1 (skip), T2 (`test_api.py`: race→409, int→400, body→413, LFI→400, stop→"stopped"), T3 (`README.md` con nota de seguridad), T4 (borrar lockfile huérfano) |

Orden: F0 → F1 → F2 → F3 → F4 → F5. F1 y F2 independientes; F5 depende de F2. Cada fase = un commit separable. Verificación final: los 7 `python3 test_*.py` verdes + sesión real con una corrida AIPerf completa (arranque → progreso SSE → ingest → tabla → stop).

**Fuera de alcance:** refactoring de módulos JS a funciones puras (v1-2); auth; backoff de polling.

## Ejecución — 2026-10-26

Hecho, un commit por fix (30 commits, `358b989f..fd5b59be`). La suite queda verde
salvo `test_help_flags.py`, que falla por el binario local (`build-sm86`) anterior
a la línea de help `--graft`: se arregla recompilando, no tocando código.

| Item | Estado | Commit |
|---|---|---|
| B2 LFI (raíces + nombre del report) | ✅ | `358b989f` |
| B1 race del probe | ✅ | `2c87a77d` |
| B6 campo no numérico → 400 | ✅ | `eff6b3dc` |
| B7 body >1 MiB → 413 / JSON roto → 400 | ✅ | `679f26b5` |
| B5 `Runner.stop` (doble kill, orden stopped) | ✅ | `91d93c10` |
| B8 escrituras atómicas | ✅ sólo atomicidad | `1cbc6dac` |
| B10 excepción inesperada → 500 + traza | ✅ | `7c938f42` |
| B9 poda de jobs | ✅ | `607ceb6b` |
| B13 tope de streams y backlog | ✅ | `e5aff474` |
| B12 cache de `aiperf --version` y del `--help` | ✅ | `dc0f0a75` |
| B11 lectura incremental del jsonl (`JsonlTail`) | ✅ | `39350969` |
| B4 watchdog `max_run_seconds` | ✅ | `f967849a` |
| B3 hijos mueren con el panel | ✅ | `6cd186e0` |
| B14 quote del modelo en `/v1/models/...` | ✅ | `715d7c3b` |
| B14 baselines por modelo | ✅ | `30a907d3` |
| B14 dataset validado contra el perfil | ✅ | `fb06bec4` |
| B14 topes de concurrency/requests/output_tokens | ✅ | `74ac7893` |
| B14 recipe validado contra el venv de convert | ✅ | `b50cd6c3` |
| N2 estado offline + poll sin unhandled rejection | ✅ | `e1b2a4af` |
| N5 dropdown abierto no se cierra | ✅ | `2081ee89` |
| N3 `encodeURIComponent` en vez de btoa/atob | ✅ | `7d3111b5` |
| N4 `flash()` sin markup | ✅ | `07faa59c` |
| v1-6 `--dimmer` a contraste legible | ✅ | `adaa33d0` |
| v1-5 puntos de estado con nombre accesible | ✅ | `163ecb99` |
| v1-9 sidenav → rail 64 px | ✅ | `ef75a775` |
| v1-8 modales accesibles (`showModal`) | ✅ | `a9bfb009` |
| N6 i18n EN completo | ✅ | `fd5b59be` |
| T1 skip sin venv AIPerf | ✅ | `0bded631` |
| T3 README del panel + nota de seguridad | ✅ | `daa03816` |
| T4 lockfile npm huérfano | ✅ | `66a5f9b5` |
| T2 cobertura de guards | ✅ en `test_api.py` (20 checks) | — |
| N1 doble EventSource / polling muerto | ✅ ya estaba en el código | — |

Desvíos respecto del plan:

- **B8**: se descartó a propósito el lock contra *lost update* en saves concurrentes
  del preset (panel de un solo usuario; dos saves simultáneos no es un escenario real).
- **N3**: en vez de volver a `data-x="${esc(v)}"` se usó `encodeURIComponent`, que es
  el patrón que ya usaba `data-enc` y sí sobrevive a un repo HF acentuado.
- **v1-6**: `--dimmer` subió a `#7f92b2` (4.9:1 sobre `--panel2`) para no invertir el
  orden con `--dim`; el hover de tabla (`--panel3`) queda en 4.4:1.
- **v1-9**: el rail se expande al pasar el mouse o al tabular dentro, así los
  submenús siguen alcanzables sin JS.
- **T4**: los paths absolutos de `config.toml` se dejan como están: son la
  configuración de este lab (el panel no adivina rutas), no un artefacto.

## Ideas de futuro (no entran en el plan)

- **Métricas ricas de AIPerf vía Prometheus** (TTFT/ITL percentiles, KV-cache usage, preemptions, goodput): AIPerf ya expone `/metrics` y las scrapea cada 333 ms durante el benchmark; hoy el panel solo muestra agregados. Es la feature de mayor valor según las mejores prácticas de dashboards LLM (framework RED+USE).
- Comparativa N runs (el modal de 2 ya existe en `bench.js:43+`; generalizar + overlay Chart.js).
- Historial persistente de alertas de Baselines; sparklines por run (infra `sparkSvg` ya existe en `live.js:70`).
- Off-canvas real de sidenav; snapshot/diff de configuración entre runs.
