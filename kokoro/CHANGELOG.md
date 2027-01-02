# Changelog

## 1.1.8

- Webbpanel: etiketten för egna uttal håller ihop på en rad, och «Pling även på natten» visas ovanför nattvolymen.

## 1.1.7

- Förvärmning (automatisk vid start/modelluppdatering och via knappen) räknas inte längre som cacheträffar/missar i panelen. Tidigare visades «0 av 8» direkt efter varje uppdatering eftersom de förvärmda fraserna syntetiserades första gången.
- Statistiken i `/data/tts-stats.json` tvingas nu skrivas till disk även vid `SIGTERM` (när HA stoppar containern för en uppdatering), så träffar/missar från det senaste minutet inte går förlorade av 1-minutersintervallen.

## 1.1.6

- Förvärmar automatiskt vanliga Assist-fraser i cachen i bakgrunden när modellen blir redo vid start och efter modelluppdatering, så första uppläsningen efter omstart blir snabb.
- Knapparna i panelen ligger nu i ett jämnt 2×2-rutnät, så «Sök modelluppdatering» inte hamnar ensam på en egen rad.
- `/api/status` exponerar fraslistan som panelen använder för förvärmning (en gemensam källa).

## 1.1.5

- Fixar trasig webbpanel i 1.1.3/1.1.4: Python tolkade `\n` i `loadForm()` som ett riktigt radbrytningstecken i JavaScript-strängen, vilket gav syntaxfel och gjorde att hela panelens script inte kördes.
- Nytt test som parser panelens JavaScript och fångar liknande fel i CI (`esprima`).

## 1.1.4

- Cacheträffar, missar och senaste syntesresultat sparas på disk (`tts-stats.json`, skrivs högst en gång per minut) så statistiken överlever omstart.
- `settings.json` och statistiken skrivs atomiskt via temporär fil + replace, så ett avbrott aldrig lämnar en halv JSON-fil.
- `stage: stable` i `config.yaml`.

## 1.1.3

- Watchdog använder nu `http://[HOST]:[PORT:8099]/health`: `loading` ger 200 (så första ONNX-exporten inte avbryts), `error` ger 503 och HA startar om add-onet.
- Webbpanelen har nu **Förvärm fraser** (fyller cachen med vanliga Assist-fraser för vald röst/tempo) och ett fält för egna uttal (`pronunciation`), som gäller direkt utan omstart.
- `/prewarm` validerar tom text och loggar fel i bakgrundstråden.
- Nytt integrationstest som kör riktiga Wyoming-events över TCP (Describe, Synthesize och strömning).

## 1.1.2

- Syntesen av första meningen startar nu parallellt med plinget i stället för efter, vilket döljer den första syntestiden bakom plinget och gör uppläsningen snabbare att komma igång.
- Nästa mening syntetiseras redan medan föregående skickas ut (en-stegs förutsyntes), med oförändrad ordning på ljudhändelserna.
- Robustare avbrytning och felhantering i Wyoming-strömmen.

## 1.1.1

- Fixar trasig svensk G2P i ONNX-backenden: fonemisering returnerade fel format (tecken för tecken) vilket förstörde rösten.
- Stabilare ONNX Runtime-sessioner (sequential, utan spinning) för lägre CPU-belastning.

## 1.1.0

- Syntesen körs med ONNX Runtime. PyTorch används bara vid konvertering, i en separat process.
- Lexikonet ligger i SQLite på disk.
- Endast en Kokoro-modell hålls i minnet åt gången.

## 1.0.35

- G2P-lexikonet laddas nu som sammanfogade IPA-strängar redan från början (i stället för att först bygga och sedan konvertera 812 343 listor). Det undviker den tillfälliga minnestoppen som gjorde att 1.0.34 ändå landade på ~1,67 GB RSS.

## 1.0.34

- Komprimerar den svenska G2P-lexikonen (812 343 ord) från listor av IPA-strängar till sammanfogade strängar: ca 370 MB mindre RAM med identisk fonemisering och oförändrad synteshastighet.
- Släpper minnet från lexikonkonverteringen via `gc.collect()` + `malloc_trim` vid modellstart och uppdatering.

## 1.0.33

- Minskar onödigt minnestryck: `torch.inference_mode()`, `torch.set_grad_enabled(False)`, `set_num_interop_threads(1)`, `gc.collect()` före `malloc_trim`, `MALLOC_TRIM_THRESHOLD_=131072` och konsekventa trådgränser för BLAS/OMP.
- Minne redovisas nu detaljerat i panelen och i startup-loggen (RSS, topp, PSS, anon, filcache) så det går att se vad som faktiskt använder RAM.

## 1.0.32

- Robustare inläsning av sparade panelöverskrivningar och visning av «–» om RAM/cache inte kan mätas.
- README och dokumentation anpassade för publicering på GitHub.

## 1.0.31

- RAM visas i GB som i Home Assistant. Cachen visas i MB upp till 1 GB. Svenskt decimalkomma.

## 1.0.30

- Tog bort knappen Uppdatera i panelens sidhuvud. Status uppdateras ändå var femte sekund.

## 1.0.29

- Knapp i panelen: Sök modelluppdatering. Hämtar nya filer och laddar om modellen.
- Cachenyckeln innehåller modellfilernas revision.
- Alla modell- och röstfiler hämtas vid start, så nya röster syns direkt.

## 1.0.28

- RAM-rutan räknar bort inaktiv filcache (`inactive_file` i `memory.stat`).
- RAM-testet läser inte längre testmaskinens egna cgroup-filer.

## 1.0.27

- Knappen **Töm TTS-cache** bredvid »Spara inställningar« rensar cachen på disk (med bekräftelse), nollställer cache-räknarna och uppdaterar prestandarutorna direkt.

## 1.0.26

- RAM-rutan läser nu containerns cgroup-minne (samma källa som HA:s add-onsida), med fallback till processens VmRSS om cgroup-filen saknas. Etiketten visar «RAM (add-on)» respektive «RAM (Kokoro, process)».

## 1.0.25

- Temaknapp i statusrutan: **Följ HA** (standard, läser HA:s ljusa/mörka tema och accentsfärg), **Blått** (tidigare utseende), **Mörkt** och **Ljust**.
- Valet sparas i webbläsaren och följer ändringar i HA-temat i realtid.

## 1.0.24

- Loggar ljudlängd och RTF **efter** tystnadstrimning, så siffrorna matchar ljudet som faktiskt spelas upp.
- Standardtempo kan nu ändras och sparas i webbpanelen.
- README: `pronunciation` i inställningstabellen och notis om omstart för add-on-inställningar.
- Tog bort `build.yaml` igen och rensade `__pycache__`.
- Test för att RTF beräknas på trimmat ljud.

## 1.0.23

- Ändringar i add-on-konfigurationen gäller även efter att webbpanelen sparat.
- Ingen meningspaus vid kommat där första meningen delas.
- Textgränsen är höjd till 5000 tecken och kapning loggas.
- Datum, klockslag, minus, procent, enheter och förkortningar skrivs ut före syntes.
- Ny inställning `pronunciation` (ord=uttal).
- Röst och tempo per anrop: `[röst=Klara tempo=0.9] Text`.
- Cachenyckeln innehåller kokoro-sv-versionen. Strömningsläget nollställs vid fel.
- Tester och arbetsflöde för färdigbyggd image.

## 1.0.22

- Tystnad i början och slutet av varje syntetiserad del klipps bort, så pauserna styrs av »Paus mellan meningar«.

## 1.0.21

- Nattläge/plingsinställningar finns nu även i HA add-on-konfigurationen (options/schema + översättningar).
- `torch_threads` fallbackar till standard (4) vid ogiltigt värde.
- Tog bort oanvänd `build.yaml` (Dockerfile används).
- README uppdaterad med nya inställningar och funktioner.

## 1.0.20

- Webbpanelen körs med `waitress` (fallback till Flask) istället för Flask dev-server.
- `/prewarm` är "snäll": hoppar över om syntes redan pågår, så Assist inte blockeras.
- Cache-hit uppdaterar mtime max en gång per dygn för mindre skrivslitage på flash/SD.
- Låset tas per saknad cache-mening (med dubbelkoll) så cache-hit inte blockerar i onödan.

## 1.0.19

- Döljer ofarliga torch-varningar från upstream (`dropout`/`weight_norm`) och Werkzeug-devserverns banner i loggen.

## 1.0.18

- Input-fältet för »Paus mellan meningar (s)« fyller nu exakt etikettens bredd, så högerkanten ligger precis under `(s)`.

## 1.0.17

- Kompakta fältbredder för »Standardröst« (150 px) och »Paus mellan meningar (s)« (110 px) i en flex-rad, så de ligger tajt bredvid varandra till vänster utan att sträckas över kortet.

## 1.0.16

- Några pixlar bredare panel (620 px) och bredare kolumn för »Paus mellan meningar (s)« så etiketten ryms på en rad.

## 1.0.15

- Snävare panelbredd (600 px) så alla kort slutar strax efter »Paus mellan meningar (s)« utan död yta till höger.
- Prestandarutornas 3×2-grid fyller kortet helt ut i högerkanten.

## 1.0.14

- Ljust/mörkt läge i webbpanelen följer systemtemat.
- Tydligare spara-meddelande och »Testhastighet« i testkortet.
- Pling- och nattfält inaktiveras när funktionen är av.
- Aktiv Assist-röst visas i statuskortet.
- Hjälpen för Home Assistant-anslutning gömd i utfällbar ruta; en enda statuspoll.
- Översättningar för `chime` och `chime_volume`.

## 1.0.13

- Kompaktare rutor under Prestanda.

## 1.0.12

- Kompaktare fält i inställningarna.
- Textrutan håller sig inom kortet.

## 1.0.11

- Prestanda visas i tre kolumner (två på smala skärmar).

## 1.0.10

- Modeller som redan finns laddas inte ner, och loggen säger det.
- Luftigare inställningar med en spara-knapp och separat statuskort.

## 1.0.9

- Meningscachen sparas på disk och överlever omstart.
- Nattläge med inställbar tid och volym.
- Statusrad i webbpanelen.
- Modeller och cache ingår inte i säkerhetskopior.

## 1.0.8

- Lägre minnesanvändning: frigör minne efter syntes och begränsar cachar.

## 1.0.7

- Pling före uppläsning, med av/på och volym i webbpanelen.

## 1.0.6

- Cache för redan syntetiserade meningar.
- POST /prewarm förbereder en text i förväg.
- Lång första mening delas vid komma för snabbare start.

## 1.0.5

- Strömmande TTS: varje mening spelas upp så fort den är klar.
- Röstens modell laddas och värms upp vid start.
- 4 CPU-trådar som standard; värdet styrs bara av add-on-konfigurationen.
- Loggar syntestid per mening.

## 1.0.4
- New option `addon_controls_voice` (default true): only the selected default voice is
  advertised as installed to Home Assistant's Wyoming integration, and any voice stored
  in the Assist pipeline is ignored. Changing the voice in the add-on panel now switches
  the Assist voice automatically (HA refreshes Wyoming info every 30 s).
- Web panel checkbox to enable/disable this behavior.

## 1.0.3
- Include the voice name in Wyoming voice descriptions so Home Assistant's Assist
  voice selector shows distinguishable names (e.g. "Stina – kvinnlig, mest uttrycksfull").

## 1.0.2
- Fix web panel under Home Assistant Ingress: API URLs now respect `X-Forwarded-Prefix`
  (or legacy `X-Ingress-Path`), so status and voice lists load and the test/save buttons work.

## 1.0.1
- Fix build on Supervisor 2026.04+: set base image directly in Dockerfile (`python:3.12-slim-bookworm`)
  and remove deprecated `build.yaml` and `advanced` config field.
- Use `init: true` (base image has no S6 overlay).

## 1.0.0
- Initial release: local Swedish TTS with `kokoro-sv` (Kokoro-82M + neural Swedish G2P).
- Wyoming TTS server on port 10200 for Home Assistant Assist (12 Swedish voices, language `sv`).
- Ingress web control panel on port 8099 for testing voices and changing default settings.
- OpenAI-compatible `/v1/audio/speech` endpoint.
- CPU-only PyTorch to keep the add-on small and fast on HA OS.
