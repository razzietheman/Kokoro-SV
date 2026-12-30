# Kokoro SV TTS – lokalt svenskt tal för Home Assistant

Lokal text-till-tal (TTS) i Home Assistant med [kokoro-sv](https://github.com/joakimeriksson/kokoro-sv)
(Kokoro-82M + neural svensk G2P). Kör helt lokalt på CPU, inga molntjänster eller API-nycklar.

Add-onet exponerar två gränssnitt:

| Port | Protokoll | Användning |
|---|---|---|
| `10200/tcp` | Wyoming TTS | Home Assistant Assist / Wyoming-integrationen |
| `8099/tcp` | HTTP (Ingress) | Inbyggd webbpanel för att testa röster och ändra standardröst |

## Röster

12 svenska röster från [Joakim/kokoro-sv-voices](https://huggingface.co/Joakim/kokoro-sv-voices):
`Alice`, `Anton`, `Björn`, `Ebba`, `Elsa`, `Greta`, `Klara`, `Lars`, `Nils`, `Oskar`, `Stina`, `Viktor`.

`Klara` och `Viktor` har egna finetunade modeller och laddas ner automatiskt vid första starten
tillsammans med huvudmodellen och den svenska G2P-modellen (~1 GB totalt, cacheas i `/data/hf-cache`).

## Installation (HA OS / Supervised)

1. Kopiera mappen `kokoro` till `/addons/kokoro` på Home Assistant-maskinen
   (denna mapp innehåller `config.yaml`, `Dockerfile`, `run.sh`, `app/`, `translations/`).
2. I HA: **Inställningar → Add-ons → Add-on Store → ⋮ → Reload**.
3. Öppna **Kokoro SV TTS** och klicka **Installera** (bygger images lokalt, första bygget laddar ner
   PyTorch CPU + paket).
4. **Starta** add-onet. Första starten laddar ner modellerna från Hugging Face; följ status i
   add-onets logg och i webbpanelen ("Laddar..." → "Redo"). Detta kan ta några minuter.
5. Öppna **Webbgränssnitt (Ingress)** för att testa rösterna.

## Koppla till Home Assistant Assist

1. **Inställningar → Enheter & tjänster → Lägg till integration** → sök **Wyoming Protocol**.
2. Ange host `homeassistant.local` (eller HA:s IP-adress) och port `10200`.
   Integrationen lägger till TTS-entiteten **Kokoro SV**.
3. **Inställningar → Röstassistenter** → öppna din Assist-pipeline → sätt
   **Text-till-tal** till **Kokoro SV**. Med `addon_controls_voice: true` (standard)
   styrs rösten av add-onets `default_voice` i webbpanelen (byts i HA inom ca 30 s).
   Sätt `addon_controls_voice: false` för att i stället välja bland alla 12 röster direkt
   i Assist-pipelinen.
4. Testa i Assist. För röststyrning behövs även en separat tal-till-text (STT) som t.ex.
   Faster-Whisper / Whisper – Ollama och Kokoro är text/LLM respektive TTS.

## Alternativt: OpenAI-kompatibelt API

`POST /v1/audio/speech` med `{"input": "Hej!", "voice": "Stina", "speed": 1.0}` returnerar WAV.

## Inställningar

| Alternativ | Standard | Beskrivning |
|---|---|---|
| `default_voice` | `Stina` | Röst som används av Home Assistant (och som standard vid direkta anrop) |
| `addon_controls_voice` | `true` | Endast `default_voice` annonseras till HA:s Wyoming-integration, så ändring av rösten i webbpanelen byter röst i Assist inom ~30 s |
| `chime` | `true` | Kort pling före uppläsning (ger direkt återkoppling medan första meningen syntetiseras) |
| `chime_volume` | `0.5` | Plingvolym (0.0–1.0) |
| `night_mode` | `false` | Sänk volymen under ett nattintervall |
| `night_start` / `night_end` | `22:00` / `07:00` | Tidsintervall för nattläge (HH:MM, kan passera midnatt) |
| `night_volume` | `0.4` | Volymskala under nattläge (0.05–1.0) |
| `night_chime` | `false` | Behåll plinget aktiverat under nattläge |
| `speed` | `1.0` | Taltempo (0.5–2.0) |
| `sentence_silence` | `0.12` | Paus mellan meningar i sekunder |
| `torch_threads` | `4` | Antal CPU-trådar för ONNX Runtime |
| `voices_repo` | `Joakim/kokoro-sv-voices` | Hugging Face-repo med röster/vikter |
| `log_level` | `info` | Loggnivå |
| `pronunciation` | `[]` | Uttalslista, en rad per ord: `ord=uttal` (t.ex. `Skövde=Sjövde`) |

Standardröst, tempo, pling, nattläge, paus och `addon_controls_voice` kan även ändras direkt i webbpanelen utan att starta om add-onet (sparas som overrides och återställs om samma nyckel ändras i HA-konfigurationen). `torch_threads`, `voices_repo` och `pronunciation` kan bara sättas i add-onets konfiguration och kräver omstart.

## Röst, tempo och uttal

Börja texten med `[röst=Klara tempo=0.9]` för att välja röst och/eller tempo för just det anropet.

Uttal rättas i add-on-konfigurationen under `pronunciation`, till exempel `- "Skövde=Sjövde"`.

## Färdigbyggd image

`.github/workflows/build.yml` bygger och publicerar imagen till GHCR när en `v*`-tagg pushas.
När paketet finns och är publikt: lägg `image: ghcr.io/<github-användare>/kokoro-sv-{arch}:<version>`
(gemener) i `config.yaml`. Utan den raden bygger HA lokalt som förut.

## Funktioner

- Strömmande Wyoming-TTS mening för mening (snabb start även på långa svar).
- Pling före uppläsning och valbart nattläge (lägre volym under angivet tidsintervall).
- Meningscache på disk i `/data/tts-cache` (överlever omstart, ingår inte i backup). Kan tömmas manuellt i webbpanelen med **Töm TTS-cache**.
- `POST /prewarm` med `{"text":"..."}` för att värma cachen i förväg (svarar 202; hoppar över om syntes pågår).
- `POST /v1/audio/speech` (OpenAI-kompatibel, WAV).
- Temaknapp i statusrutan: följ HA:s tema (standard) eller välj Blått / Mörkt / Ljust.

## Tips

- Kör gärna Ollama och Kokoro samtidigt, men sätt `ollama_keep_alive` kort (t.ex. `2m`) i
  Ollama-add-onet om du har begränsat med RAM; båda laddar modeller i minnet vid användning.
- Licens: add-onets egen kod är MIT; kokoro-sv och Kokoro-82M är Apache-2.0 med träningsdata CC0.
