# Kokoro SV TTS – lokalt svenskt tal för Home Assistant

![Version](https://img.shields.io/badge/version-1.1.7-blue)
![Home Assistant](https://img.shields.io/badge/Home%20Assistant-Add--on-41BDF5)
![License](https://img.shields.io/badge/license-MIT-green)
![100% local](https://img.shields.io/badge/100%25-local-success)

Ett Home Assistant OS-add-on som ger **lokal svensk text-till-tal (TTS)** med
[kokoro-sv](https://github.com/joakimeriksson/kokoro-sv) (Kokoro-82M + neural svensk G2P).
Ingen molntjänst, inga API-nycklar och ingen internetanslutning krävs efter första modellnedladdningen.
Körs på CPU med ONNX Runtime och är tänkt att samexistera med t.ex. ett lokalt Ollama-add-on.

Add-onet exponeras för **Home Assistant Assist** via Wyoming-protokollet och har en
inbyggd **webbpanel (Ingress)** för att testa röster, justera inställningar och se prestanda.

![Kokoro SV TTS webbpanel](docs/kokoro-panel.jpg)

## Funktioner

- **12 svenska röster** (`Alice`, `Anton`, `Björn`, `Ebba`, `Elsa`, `Greta`, `Klara`, `Lars`, `Nils`, `Oskar`, `Stina`, `Viktor`) med namn/kön/roll-beskrivningar i Assist-röstväljaren.
- **Strömmande Wyoming-TTS** mening för mening – första ljudet kommer direkt även på långa svar.
- **Svensk textnormering** före syntes: datum (`24 december` → `tjugofjärde december`), klockslag, förkortningar (`kl.`, `t.ex.`, `ca.`), minus, procent, grader och enheter (`m/s`, `mm`, `km`), plus egen uttalslista.
- **Per-anropsstyrning** med tagg i texten: `[röst=Klara tempo=0.9] God natt.`
- **Pling före uppläsning** (direkt återkoppling medan första meningen syntetiseras) och valbart **nattläge** med lägre volym.
- **Meningscache på disk** med automatisk storleksbegränsning och knapp för att tömma cachen manuellt.
- **Sök modelluppdatering** i panelen – hämtar ändrade modell-/röstfiler och laddar om modellen utan driftstopp.
- **Temaknapp** i statusrutan: följ HA:s tema (standard) eller välj Blått / Mörkt / Ljust.
- **Prestandastatistik**: senaste syntestid och RTF (på trimmat ljud), cacheträffar, cachemängd, RAM (samma cgroup-mätning som HA:s add-onsida), servertid och nattlägesstatus.
- **OpenAI-kompatibelt HTTP-endpoint** och `/prewarm` för förvärmning av cachen.

## Gränssnitt

| Port | Protokoll | Användning |
|---|---|---|
| `10200/tcp` | Wyoming TTS | Home Assistant Assist / Wyoming-integrationen |
| `8099/tcp` | HTTP (Ingress) | Webbpanel + HTTP-endpoints (`8099` exponeras inte utåt, nås via Ingress) |

```
Assist ──Wyoming :10200──▶ kokoro_tts.py ──▶ Kokoro-82M + svensk G2P (ONNX Runtime, CPU)
                                │
Ingress ──HTTP :8099────────────┘  (Flask/waitress, cache, inställningar, statistik)
```

## Röster och modeller

Rösterna kommer från [Joakim/kokoro-sv-voices](https://huggingface.co/Joakim/kokoro-sv-voices).
Vid första starten laddas modellfiler, röstvikter och G2P-modell ner till `/data/hf-cache`
(ca 1 GB) och konverteras därefter en gång till ONNX i `/data/onnx` (PyTorch körs bara i en separat
konverteringsprocess och lämnar inte kvar i minnet under drift). `Klara` och `Viktor` har egna
finetunade modeller. Filerna som redan finns på disk laddas inte ner igen, och om Hugging Face
inte kan nås fortsätter add-onet med de cachade filerna.

`/data/hf-cache` (nedladdade modeller), `/data/tts-cache` (ljudcache) och `/data/onnx`
(ONNX-export) är undantagna från HA-backup.

## Installation

### Alternativ A: som Home Assistant add-on-repository (rekommenderas)

1. Lägg till detta GitHub-repository i HA:
   **Inställningar → Add-ons → Add-on Store → ⋮ → Repositories → Lägg till repository** och ange
   `https://github.com/razzietheman/Kokoro-SV` (`repository.yaml` ligger i repots rot).
2. Öppna **Kokoro SV TTS** i Add-on Store och klicka **Installera**. Första bygget installerar
   CPU-only PyTorch och övriga beroenden.
3. **Starta** add-onet. Första starten laddar ner modellerna; följ loggen eller webbpanelen
   (”Laddar...” → ”Redo”). Detta kan ta några minuter.
4. Öppna **Webbgränssnitt (Ingress)** för att testa röster och ändra inställningar.

### Alternativ B: lokal kopia

Kopiera **innehållet** i `kokoro/` till `/addons/kokoro/` på HA-maskinen, så att
`/addons/kokoro/config.yaml` finns på plats. Klicka sedan **Reload** i Add-on Store och
**Installera/Starta**. Add-onets `/data` (modeller, cache och sparade panelinställningar)
behålls vid uppdateringar.

> **Krav:** Home Assistant OS / Supervised med Docker, `amd64` eller `aarch64`.
> Python 3.12 och glibc (Debian bookworm) används av kokoro 0.9.4 och PyTorch CPU-wheels.

## Koppla till Assist

1. **Inställningar → Enheter & tjänster → Lägg till integration** → sök **Wyoming Protocol**.
2. Ange host `homeassistant.local` (eller HA:s IP-adress) och port **`10200`**.
   Integrationen lägger till TTS-entiteten **Kokoro SV**.
3. **Inställningar → Röstassistenter** → öppna din Assist-pipeline → sätt
   **Text-till-tal** till **Kokoro SV**.
4. Med `addon_controls_voice: true` (standard) annonseras endast add-onets `default_voice`
   till HA, så rösten byts i Assist inom ca 30 s när du ändrar den i webbpanelen.
   Sätt alternativt `false` för att välja röst direkt i Assist-pipelinen.

Röststyrning kräver separat STT (t.ex. Faster-Whisper) – Kokoro är enbart TTS.

## Webbpanelen

- **Status**: körtillstånd, Wyoming-endpoint, aktiv Assist-röst och **temaknapp**
  (Följ HA / Blått / Mörkt / Ljust; valet sparas i webbläsaren).
- **Testa en svensk röst**: skriv text, välj röst och testhastighet, klicka **Lyssna**.
- **Standardinställningar för Home Assistant**: standardröst, paus mellan meningar, standardtempo,
  vem som styr Assist-rösten, pling, nattläge och egna uttal. Ändringar gäller direkt (HA läser om rösten inom ~30 s).
- **Åtgärdsknappar** (2×2-rutnät): **Spara inställningar**, **Förvärm fraser** (fyller cachen med vanliga
  Assist-fraser för vald röst/tempo; samma fraser förvärms automatiskt i bakgrunden vid start och
  modelluppdatering), **Töm TTS-cache** (med bekräftelse) och **Sök modelluppdatering**
  (visar förlopp och laddar om modellen endast om filerna ändrats).
- **Prestanda**: uppdateras automatiskt var 5:e sekund; cacheträffar/missar och senaste syntestid sparas även över omstartar (skrivs även vid `SIGTERM`). Förvärmning i bakgrunden räknas inte som träffar/missar.

## Inställningar

Alla alternativ finns i add-onets **Konfiguration**-flik; de flesta kan även ändras i webbpanelen
(webbpanelens ändringar sparas som overrides och återställs automatiskt om du ändrar samma
nyckel i HA-konfigurationen).

| Alternativ | Standard | Beskrivning |
|---|---|---|
| `default_voice` | `Stina` | Standardröst för Assist och direkta anrop |
| `addon_controls_voice` | `true` | Endast `default_voice` annonseras till HA:s Wyoming-integration |
| `chime` | `true` | Kort pling före uppläsning |
| `chime_volume` | `0.5` | Plingvolym (0.0–1.0) |
| `night_mode` | `false` | Sänk volymen under ett nattintervall |
| `night_start` / `night_end` | `22:00` / `07:00` | Tidsintervall för nattläge (HH:MM, kan passera midnatt) |
| `night_volume` | `0.4` | Volymskala under nattläge (0.05–1.0) |
| `night_chime` | `false` | Behåll plinget aktiverat under nattläge |
| `speed` | `1.0` | Taltempo (0.5–2.0) |
| `sentence_silence` | `0.12` | Paus mellan meningar i sekunder |
| `torch_threads` | `4` | Antal CPU-trådar för ONNX Runtime (kräver omstart) |
| `voices_repo` | `Joakim/kokoro-sv-voices` | Hugging Face-repo med röster/vikter (kräver omstart) |
| `log_level` | `info` | Loggnivå |
| `pronunciation` | `[]` | Uttalslista, en rad per ord: `ord=uttal` (kan även ändras i panelen) |

### Röst, tempo och uttal per anrop

Börja texten med `[röst=Klara tempo=0.9]` för att välja röst och/eller tempo för just det anropet
(gäller Wyoming/Assist och HTTP-endpoints). Exempel: `[röst=Klara tempo=0,9] God natt!`

Fasta uttal läggs i `pronunciation`, till exempel:

```yaml
pronunciation:
  - "Skövde=Sjövde"
  - "Kronoberg=Kronnobärj"
```

## HTTP-endpoints (Ingress)

| Metod | Sökväg | Beskrivning |
|---|---|---|
| `GET` | `/` | Webbpanel |
| `GET` | `/health` | Hälsokontroll (`200` när modellen är redo) |
| `GET` | `/api/status` | Status, röster, inställningar och statistik |
| `POST` | `/api/settings` | Uppdatera panelinställningar |
| `GET` | `/api/speak?text=...&voice=...&speed=...` | WAV med pling och ev. nattvolym |
| `POST` | `/v1/audio/speech` | OpenAI-kompatibelt WAV (`{"input": "...", "voice": "Stina", "speed": 1.0}`) |
| `POST` | `/prewarm` | Förvärm meningscachen med `{"text": "..."}` (hoppas över om syntes pågår) |
| `POST` | `/api/cache/clear` | Töm ljudcachen på disk |
| `POST` / `GET` | `/api/model/update` | Starta / avläs modelluppdatering |

Alla api-sökvägar nås under Ingress-prefixet (t.ex. `/api/hassio_ingress/<token>/api/status`);
panelen löser prefixet automatiskt via `X-Forwarded-Prefix` / `X-Ingress-Path`.

## Utveckling och tester

```bash
pip install numpy flask==3.1.0 wyoming==1.12.0 pytest esprima
pytest -q kokoro/tests
```

`.github/workflows/build.yml` kör testerna och bygger/publicerar images till GHCR
(`ghcr.io/razzietheman/kokoro-sv-<arch>:<version>`) vid `v*`-taggar eller manuell körning.
För att använda en färdigbyggd bild, lägg till `image:` i `kokoro/config.yaml`
(annars bygger HA imagen lokalt).

## Resurser och tips

- CPU-only PyTorch (~2 GB vid installering) används bara för engångskonvertering till ONNX; själva syntesen körs med ONNX Runtime på CPU.
- Modeller ~1 GB på disk plus en ONNX-export i `/data/onnx`. Lexikonet ligger i SQLite på disk och endast en Kokoro-modell hålls i minnet åt gången.
- Kör gärna Ollama och Kokoro samtidigt, men sätt `ollama_keep_alive` kort (t.ex. `2m`) om RAM är begränsad.
- Loggen är tyst om kända ofarliga upstream-varningar och panelens statuspollning.

## Felsökning

| Symptom | Åtgärd |
|---|---|
| Status fastnar på »Laddar...« | Första starten hämtar ca 1 GB modeller och kan konvertera dem till ONNX (tar några minuter). Följ add-on-loggen; vid nätverksfel används redan cachade filer i `/data/hf-cache`. Starta om add-onet när nätverket fungerar. |
| Assist hittar inte rösten | Kontrollera att Wyoming-integrationen pekar på `homeassistant.local` (eller HA:s IP) port `10200`, att add-onet är igång (`/health` eller loggen »Kokoro SV redo«) och välj **Kokoro SV** som TTS i Assist-pipelinen. |
| Röständring syns inte i Assist | HA:s Wyoming-integration läser om röstlistan var 30:e sekund. Med `addon_controls_voice: true` räcker det att byta standardröst i panelen; annars väljs rösten i pipelinen. |
| Hög minnesanvändning | Sänk `torch_threads` (t.ex. till 2) och undvik att köra tunga Ollama-modeller samtidigt; `ollama_keep_alive: 2m` hjälper. Kontrollera RAM-rutan i panelen. |
| Bygget misslyckas | Add-onet kräver HA OS/Supervised med Docker på `amd64` eller `aarch64`. Första bygget hämtar CPU-only PyTorch (~2 GB); kontrollera diskutrymme och nätverk. |
| Vill börja om med modellerna | Stoppa add-onet, ta bort `/data/hf-cache`, `/data/onnx` (och ev. `/data/tts-cache`) via HA:s filtillägg eller SSH och starta igen. Katalogerna är undantagna från backup. |

## Tack och licens

Add-onets egen kod: **MIT** (se [LICENSE](LICENSE)).  
Beroenden och modeller: [kokoro-sv](https://github.com/joakimeriksson/kokoro-sv) och Kokoro-82M
(Apache-2.0, träningsdata CC0), [Kokoro](https://github.com/hexgrad/kokoro),
[wyoming](https://github.com/rhasspy/wyoming), [Flask](https://flask.palletsprojects.com/) och
[waitress](https://docs.pylonsproject.org/projects/waitress/).
