# Agentic RAG chatbot – követelmények és megvalósítás

## Problémameghatározás és adatforrás

### Problémaválasztás

A mérnöki döntések szétszórva élnek ADR-ekben, process leírásokban, valamint biztonsági 
szabályzatokban. A választott use case azt célozza, hogy segítsen bizonyos döntések meghozatalában még a tervezési fázisban.
Tipikus példa: *„Szenzitív adatokat kezelő chatbotot terveznénk nem EU-s
régióban egy külső szolgáltató modelljével. Ekkor milyen szabályozás vonatkozik a megvalósításra?”*

### Miért ezt?

Egy szabályzatba ütköző terv, például ha ügyféladat kerül harmadik fél
modelljéhez az EU-n kívül, a megépítése után drágán javítható. A megsértett szabály ráadásul gyakran
olyan dokumentumban van, amelyet a terv készítője meg sem nyitott. Az EU-s adatrezidencia és az AI-governance
követelmények miatt ez ma minden szoftvercégnél valós kockázat.

### Milyen felhasználói igényt elégít ki? 
A fejlesztő, tech lead vagy architekt még a korai fázisban validálni tudja, hogy a terve megengedett-e, 
és mely dokumentumok támasztják ezt alá.

### Miért előnyös rá az agentic RAG megközelítés?


- részfeladatokra bontja a több témát érintő kérdést, és mindegyiket külön kutatja;
- újrakeres, ha egy részfeladat nem talál releváns forrást, és találgatás helyett megmondja, mire nem
  tudott válaszolni;

Egyetlen ilyen kérdés több keresést, egy
szabályellenőrzést és egy olyan keresést igényel, amely az ellenőrzés eredményétől függ. 
Egy rögzített pipeline ezek egyikét sem végzi el.
 
### Adatforrás

A tudásbázis 19, saját írású Markdown dokumentum a [data/kb/](../../data/kb/) mappában: 7 ADR, 7 szabályzat
és 5 runbook. Ezek fiktív doksik és nem is nagyok, cserébe mutatják mit képzeltem el. 
A compliance-szabályok külön, adatként szerepelnek: [data/rules/compliance-rules.yaml](../../data/rules/compliance-rules.yaml),
11 szabály, mindegyik egy tudásbázis-fájlra hivatkozik.

**Minőségi feldolgozás** ([ingest/pipeline.py](../../packages/ingest/src/govassist/ingest/pipeline.py)):

- front matter és Markdown-tisztítás;
- címsor szerinti szakaszolás (`MarkdownHeaderTextSplitter`), majd legfeljebb 800 karakteres, 80 karakter
  átfedésű darabok;
- minden darab elején a „cím – szakasz” előtag, metaadatként `source`, `doc_type`, `title` és `section`,
  így a válasz fájlra és szakaszra pontosan tud hivatkozni;
- az olvashatatlan vagy üres fájlt figyelmeztetéssel kihagyja, nem áll le miatta.

**Skálázható integráció:**

A LangChain indexing API és egy record manager minden darab hash-ét tárolja, csak az új darabokat embeddeli, a módosult és törölt fájlok darabjait törli.
Ha az embedding modell vagy a darabolási stratégia változik, az index újraépül. A fájlok olvasása és darabolása a beágyazással párhuzamosan halad, így a memóriában
  egyszerre csak nagyjából egy batch van. Minden szakasz egy interfész mögött van, így ha komolyan gondoljuk akkor bővíthető, cserélhető moduláris a pipeline.


### Modellválasztás

Fizetős API nincs: a modell **`qwen3.5:9b`**, helyben, Ollamán futtatva ([llm.py](../../packages/api/src/govassist/api/llm.py)).

Ha az Ollama nem érhető el, vagy a modell nincs letöltve, a kliens érthető hibával áll le, és a UI ezt
mutatja.

A választás alapja hét tool-hívásra képes helyi modell összehasonlítása ugyanazokkal a kérdésekkel,
promptokkal és géppel (Apple M4, 24 GB; [reports/eval/models.md](../../reports/eval/models.md)). Két
oszlop 56 tool-hívási kérdésen alapul: ebből 32 ellenőrzést igénylő konkrét felállást ír le, 24 pedig
általános kérdés, amelyhez nem kell ellenőrzés. A többi oszlop a 19 értékelő kérdésen mért.

| Modell | Méret | Helyesen ellenőrzött felállás (32-ből) | Ellenőrzés nélkül hagyott általános kérdés (24-ből) | Context recall | Context precision | Mp / kérdés |
|---|---|---|---|---|---|---|
| `qwen3.5:9b` (alapértelmezett) | 6,6 GB | 32 | 22 | 1,00 | 0,78 | 24,6 |
| `qwen3.5:4b` | 3,3 GB | 28 | 23 | 1,00 | 0,76 | 17,6 |
| `gemma4:e4b` | 6,6 GB | 25 | 24 | 1,00 | 0,73 | 15,8 |
| `granite4.1:3b` | 2,1 GB | 32 | 6 | 1,00 | 0,67 | 9,0 |
| `llama3.2:3b` | 2,0 GB | 32 | 3 | 0,97 | 0,67 | 9,0 |
| `ministral-3:3b` | 3,0 GB | 8 | 24 | 0,84 | 0,62 | 13,4 |
| `lfm2.5:8b` | 5,2 GB | 0 | 24 | 0,82 | 0,60 | 16,1 |

**Trade-offok:**

- *Minőség:* a `qwen3.5:9b` az egyetlen, amely mindkét kérdéstípust szinte mindig jól kezeli, és minden
  elvárt dokumentumot megtalál.
- *Sebesség:* ez a leglassabb: egy felhasználónál kérdésenként kb. 23 mp a medián, egy compliance kérdés
  akár 81 mp. Kb. 8 GB szabad memóriát igényel.
- *Gyorsabb alternatíva:* a `qwen3.5:4b` kb. 30%-kal gyorsabb, és az értékelés minden ítéletét eltalálja,
  de 32-ből 4 felállás ellenőrzését kihagyta. Beállítás: `GOVASSIST_LLM_MODEL=qwen3.5:4b`.
- *Kis modellek:* a 3B-s modellek közel háromszor gyorsabbak, de szinte minden általános kérdésnél is
  meghívják a toolt, kitalált argumentumokkal.
- *Költség:* $0, API-kulcs nélkül; hálózati forgalom csak a helyi Ollama felé megy.

A tesztek nem igényelnek modellt: egy determinisztikus mock ([tests/support/dummy_llm.py](../../tests/support/dummy_llm.py))
ugyanazt a `BaseLLM` interfészt valósítja meg, így a teljes tesztkészlet hálózat nélkül fut.

## Értékelés és teljesítményelemzés

### Funkcionális értékelés

A [benchmarks/eval/questions.yaml](../../benchmarks/eval/questions.yaml) **19 kérdést** tartalmaz:

- 6 egytémás;
- 6 több témás;
- 4 compliance kérdés, elvárt ítélettel és elbukó szabályokkal;
- 3 témán kívüli kérdés, ahol az elvárt viselkedés a „nem tudom megválaszolni”.

Mindegyik a **teljes agentic workflow-n** fut végig. Az eredmények és minden lépés nyoma MLflow-ban
tárolódik.

| Metrika | Mit mér |
|---|---|
| Context recall (Ragas, ID-alapú) | az elvárt tudásbázis-fájlok mekkora része van a válasz forrásai között |
| Context precision (Ragas, ID-alapú) | a válasz forrásfájljainak mekkora része elvárt (alsó becslés) |
| Semantic similarity (Ragas) | a válasz és a referenciaválasz koszinusz-hasonlósága |
| Verdict correct | a PASS/FAIL és az elbukó szabályok pontosan az elvártak |
| Abstention correct | csak a témán kívüli kérdésnél mondja, hogy nem tud válaszolni |

Eredmény ([reports/eval/results.md](../../reports/eval/results.md), `qwen3.5:9b`, 19 kérdés, 0 hibás futás):

| | összes | egytémás | több témás | compliance |
|---|---|---|---|---|
| Context recall | 1,00 | 1,00 | 1,00 | 1,00 |
| Context precision | 0,78 | 0,81 | 0,94 | 0,50 |
| Semantic similarity | 0,78 | 0,81 | 0,79 | 0,71 |
| Verdict correct | 1,00 | – | – | 1,00 |
| Abstention correct | 1,00 | 1,00 | 1,00 | 1,00 |
| Mp / kérdés | 25,80 | 16,54 | 26,34 | 55,37 |

**Következtetések:**

- **A visszakeresés megtalálja a jó dokumentumokat.** Minden elvárt fájlt idéz a workflow. A compliance
  kérdések precizitása azért alacsonyabb (0,50), mert minden kiértékelt szabály dokumentuma bekerül a
  forrásokba, az elvárt listán viszont csak a fő források szerepelnek.
- **A részfeladatokra bontás és a tool-vezérelt keresés adja a mérhető nyereséget.** Ez a fenti ablációs
  táblázatból látszik.
- **A szemantikus hasonlóság nem ellenőriz tényeket.** Egy „30 nap” → „60 nap” csere után is 0,99 a
  pontszám, és hosszabb válaszoknál csökken. Ezért egy workflow két változatának összevetésére jó,
  különböző workflow-k rangsorolására nem.
- **A prompt egy modellre van hangolva.** Modell- vagy promptváltás után az értékelést újra kell futtatni:
  a `llama3.2:3b`-re írt prompttal a `qwen3.5:9b` egyik compliance kérdésnél sem hívta a toolt.
- **Kis helyi modell nem megbízható hűségbíró.** A `llama3.2:3b` 9 kalibrációs válaszból 8–9-et elutasított,
  a helyes elutasításokat is. Ezért a `verify_answer` determinisztikus hivatkozás-ellenőrzés.

### Teljesítményteszt (load scenario)

A [locustfile](../../benchmarks/loadtest/locustfile.py) **100 lekérdezést** küld a futó API `POST /ask`
végpontjára. A kérdések az értékelő készletből jönnek, visszatevéses mintavétellel (seed 42); 2
párhuzamos felhasználó küldi őket, szünet nélkül. A futás `qwen3.5:9b`-vel, `OLLAMA_NUM_PARALLEL=4`
beállítással, Apple M4-en készült
([reports/loadtest/report.html](../../reports/loadtest/report.html),
[report_stats.csv](../../reports/loadtest/report_stats.csv)).

**Alapvető latencia-metrikák:** 100 kérés, 0 hiba, 0,05 kérés/mp; átlag 38,2 mp, p50 34,0 mp, p95
88,0 mp, maximum 103,4 mp.

A teszt a válaszban visszakapott időzítésekből hívástípusonként is összesít:

| Hívás | Hívás / kérdés | Mp / kérdés | Az átlagos latencia arányában |
|---|---|---|---|
| LLM `answer` | 0,8 | 18,58 | 49% |
| LLM `grade_batch` | 1,4 | 10,41 | 27% |
| LLM `decompose` | 1,0 | 9,89 | 26% |
| LLM `request_compliance_check` | 0,2 | 2,22 | 6% |
| keresés `retrieval` | 2,3 | 0,42 | 1% |
| LLM `rewrite` | 0,1 | 0,18 | 0,5% |

A párhuzamos részfeladatok hívásai összeadódnak, ezért az arányok összege 100% fölött van.

**Fő szűk keresztmetszet: az LLM-dekódolás, elsősorban a válaszíró `answer` hívás** (az átlagos latencia
49%-a). A visszakeresés csak 1%, így egy gyorsabb index nem lenne érezhető. Az Ollama egy GPU-n dekódol:
`OLLAMA_NUM_PARALLEL=4` mellett 4 párhuzamos felhasználó 27%-kal nagyobb áteresztőképességet kapott
(`llama3.2:3b`-vel mérve), nem négyszereset.

**Optimalizálási javaslatok:**

1. **Kevesebb LLM-hívás (megvalósítva, mérve).** A lépések:
   - kötegelt relevancia-értékelés;
   - távolsági kapu;
   - LLM nélküli elutasítás a témán kívüli kérdésekre;
   - a compliance-hívás kihagyása, ha a kérdés nem említi mindhárom paramétert (kérdésenként 1,0 → 0,2
     hívás, +12% áteresztőképesség).

   Minden mérés a [reports/loadtest/history.md](../../reports/loadtest/history.md) fájlban van.
2. **A válasz streamelése és gyorsítótárazása (következő lépés).** Az `answer` tokenek UI-ba
   streamelése az első szavakig csökkenti az érzékelt várakozást. A normalizált kérdésre és az
   index-verzióra kulcsolt gyorsítótár az ismételt demókérdéseknél a teljes futást megspórolja.

## Értékelési szempontok

- **Kódminőség és olvashatóság.** A `ruff` lint és formázás docstring- és típusannotáció-szabályokkal fut,
  a `mypy` szigorú módban ellenőriz. A tesztek típusonként külön mappában vannak (unit, integration, e2e,
  packaging), 90%-os lefedettségi küszöbbel. A CI minden pusholásnál lefuttatja mindezt és megépíti az
  image-eket. A felelősségek külön modulokban élnek: orchestráció (`workflow/`), visszakeresés (`rag/`),
  eszközök (`tools/`), megjelenítés (`ui/`).
- **Reprodukálhatóság.** Egyetlen `uv.lock` rögzíti a függőségeket minden image-hez és a CI-hoz, az image-ek
  digest szerint rögzítettek, és a tesztek modell és hálózat nélkül futnak. Egy csomagolási teszt
  ellenőrzi, hogy a README számai megegyeznek a commitolt riportokkal, és hogy a README-ben szereplő
  diagram a kódból generált gráf.
- **A problémaválasztás relevanciája és indoklása.** Lásd [Problémameghatározás és
  adatforrás](#problémameghatározás-és-adatforrás). Az agentic lépések hasznát az abláció számszerűen
  igazolja.
- **Az agentic architektúra és a LangGraph-implementáció minősége.**
  - 8 csomópont, párhuzamos `Send` fan-out, 3 feltételes elágazás és korlátos ciklusok;
  - külön fordított, önállóan futtatható és tesztelhető RAG algráf;
  - reducerekkel kezelt állapot és egy tool-hívással elért determinisztikus compliance-motor.

  Az indoklás a [ADRekben](../architecture/decisions/) olvasható.
- **Az értékelési módszertan és a levont következtetések.** Ragas ID-alapú metrikák, compliance- és
  elutasítás-ellenőrzés, MLflow-ban követett futások, ablációs és modell-összehasonlító mérés. A korlátok
  is le vannak írva: kicsi a kérdéskészlet, és a távolsági kaput, valamint a promptokat ezen hangoltuk.
- **A teljesítményelemzés és a bottleneck-analízis mélysége.** Hívástípusonkénti időzítés a válaszban, a
  Locust-riport külön sorai, az optimalizálások mért előzményei
  ([history.md](../../reports/loadtest/history.md)), és két konkrét javaslat.

## Telepítés és futtatás

**Docker Compose-zal** (csak Docker kell):

```bash
docker compose up -d --build                       # UI: http://localhost:8501, majd az első példakérdés
docker compose run --rm ingest                     # a data/kb módosítása után
docker compose --profile docs up -d structurizr    # architektúra-dokumentáció: http://localhost:8080
docker compose --profile analytics up -d mlflow    # értékelési futások: http://localhost:5001
```

Az első indítás letölti a modellt (`qwen3.5:9b`, kb. 6,6 GB). Macen a konténerben nincs GPU, ezért ott a
válaszok lassabbak; a mért számok natív Ollamával készültek.

**Helyben (uv):**

```bash
OLLAMA_NUM_PARALLEL=4 ollama serve && ollama pull qwen3.5:9b
uv sync
uv run python -m govassist.ingest                      # index építése; az újrafuttatás inkrementális
uv run uvicorn govassist.api.server:app --port 8000    # backend, http://localhost:8000/docs
uv run govassist-ui                                    # frontend, http://localhost:8501
```

**Tesztek és benchmarkok:**

```bash
uv run pytest -q                                       # minden teszt, modell és hálózat nélkül
uv run ruff check . && uv run mypy
uv run python -m benchmarks.eval.run_eval              # funkcionális értékelés (--ablation: abláció)
uv run locust                                          # terheléses teszt (futó API kell)
```

**Az architektúra Structurizrben.** A `docker compose --profile docs up -d structurizr` parancs után a
<http://localhost:8080> címen 12 diagram érhető el:

- rendszerkontextus és konténerek;
- az API, az ingestion és a UI komponensei;
- dinamikus nézetek egy kérdésről, egy workflow-futásról, egy RAG-futásról és egy ingestionről;
- a compose és a uv telepítés.

Ugyanott olvasható a 10 fejezetes leírás és a 12 architektúra-döntés is. A forrásuk:
[docs/architecture/](../architecture/workspace.dsl).
