# Agentic RAG chatbot prototípus – követelmények és megvalósítás

Ez a dokumentum a feladatleírás (*Medior/Senior AI Engineer – Agentic RAG Chatbot Prototípus
Fejlesztése*) követelményeit veszi sorra. Mindegyiknél leírja, hogyan teljesül, és hol található a
megvalósítás a repozitóriumban. A fő, angol nyelvű dokumentáció a [README](../../README.md); az
architektúra C4-modellje, részletes leírása és döntési naplója a [docs/architecture](../architecture/workspace.dsl)
mappában van, és Structurizrben böngészhető (lásd [Telepítés és futtatás](#telepítés-és-futtatás)).

A megoldás neve **GovAssist**: egy agentic RAG asszisztens, amely mérnöki és AI-governance kérdésekre
válaszol architektúra-döntések (ADR-ek), incidenskezelési runbookok és biztonsági, illetve AI-governance
szabályzatok alapján, forrásmegjelöléssel és determinisztikus megfelelőségi (compliance) ítélettel.

## Összefoglaló

| Követelmény | Teljesül | Megvalósítás |
|---|---|---|
| Valós probléma, indoklással | igen | Mérnöki és AI-governance megfelelőség ellenőrzése a tervezés idején ([Problémameghatározás](#problémameghatározás-és-adatforrás)) |
| LangGraph workflow, legalább 5 node | igen | 8 csomópont: [workflow/graph.py](../../packages/api/src/govassist/api/workflow/graph.py) |
| Autonóm döntéshozatal (conditional routing) | igen | 3 feltételes elágazás: `research_sends`, `route_to_compliance_or_answer`, `route_after_verify`; a RAG algráfban `route_after_grading` |
| Részfeladatokra bontás, önálló végrehajtás | igen | `decompose` + párhuzamos `research_subtask` ágak (LangGraph `Send`) |
| Állapotkezelés a köztes eredményekhez | igen | `WorkflowState` reducerekkel: [state.py](../../packages/api/src/govassist/api/state.py) |
| Legalább 2 tool, egy nem visszakeresési | igen | `search_knowledge_base` (visszakeresés) és `check_compliance` (determinisztikus szabályellenőrzés) |
| Dedikált, moduláris RAG algráf | igen | Külön fordított gráf: [rag/graph.py](../../packages/api/src/govassist/api/rag/graph.py) |
| Szöveges adatforrás, minőségi és skálázható feldolgozás | igen | 19 Markdown dokumentum; inkrementális, port-adapter felépítésű ingestion |
| Nyílt forráskódú, helyi LLM, indoklással | igen | `qwen3.5:9b` Ollamán, 7 modell összehasonlítása után |
| Streamlit UI az ágens lépéseivel | igen | Élő „Agent steps” panel, válasz, compliance ítélet, források |
| Dockerfile (+ docker-compose) | igen | Egy Dockerfile 3 targettel, compose 5 alapszolgáltatással és 2 opcionális profillal |
| 10–20 kérdéses funkcionális értékelés | igen | 19 kérdés, Ragas-metrikák, ablációs vizsgálat |
| Terheléses teszt (50–200 lekérdezés) | igen | 100 lekérdezés Locusttal; latencia, szűk keresztmetszet, 2 javaslat |
| README a négy kötelező tartalommal | igen | [README](../../README.md); egy csomagolási teszt ellenőrzi a fejezeteket és a számokat |

## Problémameghatározás és adatforrás

### Problémaválasztás

A mérnöki döntések szétszórva élnek ADR-ekben, runbookokban, valamint biztonsági és AI-governance
szabályzatokban. A választott felhasználási eset egy olyan terv ellenőrzése még a megvalósítás előtt,
amely ezek valamelyikébe ütközhet. Tipikus példa: *„Ügyféladatokat kezelő chatbotot terveznénk nem EU-s
régióban, külső szolgáltató modelljével: mely ADR-ek, biztonsági szabályzatok és incidens-runbookok
vonatkoznak rá?”*

### Indoklás

**Miért releváns a probléma?** Egy szabályzatba ütköző terv, például ha ügyféladat kerül harmadik fél
modelljéhez az EU-n kívül, a megépítése után drágán javítható. A megsértett szabály ráadásul gyakran
olyan dokumentumban van, amelyet a terv készítője meg sem nyitott. Az EU-s adatrezidencia és az AI-governance
követelmények miatt ez ma minden szoftvercégnél valós kockázat.

**Milyen felhasználói igényt elégít ki?** A fejlesztő, tech lead vagy architekt még építés előtt tudni
akarja, hogy a terve megengedett-e, és mely dokumentumok mondják ezt. Ma ehhez több dokumentumot kell
megkeresnie és elolvasnia, majd kézzel összeraknia a választ. A kulcsszavas keresés dokumentumokat ad,
nem válaszokat, egy sima chatbot pedig nem mondja meg, honnan származik a válasza. A GovAssist egy
felületen:

- részfeladatokra bontja a több témát érintő kérdést, és mindegyiket külön kutatja;
- újrakeres, ha egy részfeladat nem talál releváns forrást, és találgatás helyett megmondja, mire nem
  tudott válaszolni;
- minden válasznál megjelöli a forrásfájlt és a szakaszt;
- strukturált, megismételhető PASS/FAIL megfelelőségi ítéletet ad, minden szabályt a forrásszabályzatához
  kötve.

**Miért előnyös rá az agentic RAG megközelítés?** Egyetlen ilyen kérdés több keresést, egy
szabályellenőrzést és egy olyan keresést igényel, amely az ellenőrzés eredményétől függ. Egy rögzített
„keress, majd válaszolj” pipeline ezek egyikét sem végzi el. Az ablációs mérés megmutatja, mit ad hozzá
az egyes agentic lépés: a 19 értékelő kérdést egy-egy lépés kikapcsolásával futtattuk le
([reports/eval/ablation.md](../../reports/eval/ablation.md), `qwen3.5:9b`).

| A sima RAG hibája | Agentic lépés | Teljes workflow → lépés kikapcsolva |
|---|---|---|
| Egy keresés a több témát érintő kérdésre csak a domináns témát hozza | `decompose` + párhuzamos `research_subtask` | context recall 1,00 → 0,85; több témás kérdéseken 1,00 → 0,75 |
| A compliance válasz azt idézi, amit a kérdés említ, nem azt, amin az ítélet alapul | compliance tool + `collect_rule_evidence` | compliance kérdéseken 1,00 → 0,79 |
| A válasz nem nevez meg forrást, vagy nem létező fájlt idéz | `verify_answer` (hivatkozás-ellenőrzés) | nincs változás: minden piszkozat átment |
| Gyenge találatra is válaszol | relevancia-értékelés, lekérdezés-átírás, kifejezett „nem tudom megválaszolni” | átírás nélkül: nincs változás |
| Mind a fenti | sima RAG: keresés, értékelés, válasz | context recall 1,00 → 0,74; compliance kérdéseken 1,00 → 0,33 |

### Adatforrás

A tudásbázis 19, saját írású Markdown dokumentum a [data/kb/](../../data/kb/) mappában: 7 ADR, 7 szabályzat
és 5 runbook. Ezek egy kitalált cég dokumentumai, valós szervezetre nem utalnak. A compliance-szabályok
külön, adatként szerepelnek: [data/rules/compliance-rules.yaml](../../data/rules/compliance-rules.yaml),
11 szabály, mindegyik egy tudásbázis-fájlra hivatkozik.

**Minőségi feldolgozás** ([ingest/pipeline.py](../../packages/ingest/src/govassist/ingest/pipeline.py)):

- front matter és Markdown-tisztítás;
- címsor szerinti szakaszolás (`MarkdownHeaderTextSplitter`), majd legfeljebb 800 karakteres, 80 karakter
  átfedésű darabok;
- minden darab elején a „cím – szakasz” előtag, metaadatként `source`, `doc_type`, `title` és `section`,
  így a válasz fájlra és szakaszra pontosan tud hivatkozni;
- az olvashatatlan vagy üres fájlt figyelmeztetéssel kihagyja, nem áll le miatta.

**Skálázható integráció:**

- *Inkrementális futás.* A LangChain indexing API és egy record manager minden darab hash-ét tárolja:
  csak az új darabokat embeddeli, a módosult és törölt fájlok darabjait törli.
- *Automatikus újraépítés.* Ha az embedding modell vagy a darabolási stratégia változik, az index
  újraépül.
- *Streamelés.* A fájlok olvasása és darabolása a beágyazással párhuzamosan halad, így a memóriában
  egyszerre csak nagyjából egy batch van.
- *Bővíthetőség.* Minden szakasz egy kis interfész mögött van (`DocumentSource`, betöltő
  fájlkiterjesztésenként, `Chunker`, `VectorIndex`). Egy új formátum (most: Markdown, szöveg, PDF), új tároló
  vagy új vektoradatbázis egy új implementáció és egy bekötő sor.

## Architektúra és agentic működés

### Agentic workflow (LangGraph)

A fő workflow egy LangGraph `StateGraph` **8 csomóponttal**
([workflow/graph.py](../../packages/api/src/govassist/api/workflow/graph.py),
[workflow/nodes.py](../../packages/api/src/govassist/api/workflow/nodes.py)). Az ábra a
`govassist.api.workflow.export_mermaid()` kimenete; a szaggatott nyilak a feltételes élek.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	decompose(decompose)
	request_compliance_check(request_compliance_check)
	research_subtask(research_subtask)
	check_completeness(check_completeness)
	run_compliance_check(run_compliance_check)
	collect_rule_evidence(collect_rule_evidence)
	synthesize_answer(synthesize_answer)
	verify_answer(verify_answer)
	__end__([<p>__end__</p>]):::last
	__start__ --> decompose;
	check_completeness -.-> run_compliance_check;
	check_completeness -.-> synthesize_answer;
	collect_rule_evidence --> synthesize_answer;
	decompose --> request_compliance_check;
	request_compliance_check -.-> research_subtask;
	research_subtask --> check_completeness;
	run_compliance_check --> collect_rule_evidence;
	synthesize_answer --> verify_answer;
	verify_answer -.-> __end__;
	verify_answer -.-> synthesize_answer;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

| Csomópont | Feladata |
|---|---|
| `decompose` | Az LLM-mel 1–4 részfeladatra bontja a kérdést (sémához kötött JSON-lista); használhatatlan válasznál a kérdés maga lesz az egyetlen részfeladat. |
| `request_compliance_check` | Felajánlja az LLM-nek a compliance toolt (`bind_tools`). A modell dönti el, meghívja-e, és milyen argumentumokkal. Ha a kérdés nem említ adatot, régiót és modellt, LLM-hívás nélkül kihagyja. |
| `research_subtask` | Részfeladatonként egy párhuzamos ág (`Send`, map-reduce), amely lefuttatja a RAG algráfot. |
| `check_completeness` | Összefésüli az ágakat, és felírja a forrás nélküli részfeladatokat (`unanswered`). |
| `run_compliance_check` | Lefuttatja a modell által kért tool-hívást: PASS/FAIL és az összes kiértékelt szabály. |
| `collect_rule_evidence` | A tool kimenete vezérli a keresést: minden kiértékelt szabály forrásdokumentumában külön keres. |
| `synthesize_answer` | Megírja a választ a részfeladatok találataiból, az ítéletből és a szabályok szövegéből. Megnevezi a megválaszolatlan részfeladatokat; ha semmit sem talált, LLM-hívás nélkül, rögzített szöveggel jelzi, hogy nem tud válaszolni. |
| `verify_answer` | Determinisztikus hivatkozás-ellenőrzés: a válasz nevezzen meg forrást, és csak olyan fájlt idézzen, amelyet a keresés visszaadott. Különben egyszer újraíratja. |

**Autonóm döntéshozatal (conditional routing).** A gráf futás közben dönt:

- *Mennyi munka kell?* A `decompose` választja meg a részfeladatok számát, a `research_sends` ennyi
  párhuzamos ágat indít.
- *Fusson-e tool?* A modell dönt a `check_compliance` hívásáról; a `route_to_compliance_or_answer` ennek
  megfelelően a compliance-ellenőrzésre vagy egyenesen a válaszra irányít.
- *Elég jó-e a válasz?* A `route_after_verify` a nem alátámasztott piszkozatot egyszer visszaküldi, az
  indoklással együtt.
- *Kell-e újra keresni?* A RAG algráf `route_after_grading` függvénye csak akkor írja át a lekérdezést, ha
  nincs releváns találat, van a kérdéshez közeli darab, és maradt átírási keret.

Minden ciklus korlátos: legfeljebb 2 lekérdezés-átírás részfeladatonként és 2 válaszpiszkozat, így minden
futás véget ér.

**Részfeladatokra bontás és önálló végrehajtás.** A részfeladatok egymástól függetlenek, ezért
párhuzamosan futnak. Egy kérdés így a leglassabb részfeladatára vár, nem a részfeladatok idejének
összegére. Mindegyik ág a saját RAG algráfját futtatja, és csak a saját eredményét írja az állapotba.

**Állapotkezelés.** A `WorkflowState` ([state.py](../../packages/api/src/govassist/api/state.py)) tárolja a
köztes eredményeket. Ez szerződés is: a UI, az értékelés és a terheléses teszt is ezt olvassa.

| Kulcs | Tartalom |
|---|---|
| `subtasks` | a részfeladatok |
| `results` | részfeladatonkénti RAG-eredmény (`merge_dicts` reducer: a párhuzamos ágak saját bejegyzést adnak hozzá) |
| `unanswered` | a forrás nélküli részfeladatok |
| `compliance_params`, `compliance_result` | a tool-hívás ellenőrzött argumentumai és az ítélet |
| `rule_evidence` | a szabályok forrásdokumentumaiból visszakeresett szöveg |
| `answer`, `answer_attempts`, `answer_feedback`, `sources` | a válasz, a piszkozatok száma, az elutasítás oka, a források |
| `steps` | minden csomópont lépése névvel, státusszal és időtartammal (`operator.add` reducer); a UI ebből rajzol |

### Eszközök (tools)

Két LangChain tool van a `govassist.api.tools` csomagban:

1. **`search_knowledge_base`** ([tools/knowledge_retrieval/tool.py](../../packages/api/src/govassist/api/tools/knowledge_retrieval/tool.py)):
   szemantikus keresés a Chroma indexben, opcionálisan egyetlen dokumentumon belül. A RAG algráf minden
   lekérdezéshez meghívja, a `collect_rule_evidence` pedig szabályforrásonként.
2. **`check_compliance`** ([tools/compliance/](../../packages/api/src/govassist/api/tools/compliance/check.py)):
   **nem visszakeresési célú eszköz.** Egy tiszta függvény, `check_compliance(workload, rules)`, amely egy
   típusos `Workload`-ot (`data_type`, `hosting_region`, `model_type`, `scenario`) értékel ki a YAML-ban
   leírt engedélyező (allow-list) szabályok szerint. Amit szabály nem enged, az elbukik (fail closed). Az
   LLM tool-hívással kéri, és maga választja az argumentumokat; a workflow ellenőrzi őket. Az ítélet soha
   nem az LLM-től jön: ugyanazok az argumentumok mindig ugyanazt az ítéletet adják, és minden szabály
   megnevezi a forrásszabályzatát.

A két tool láncolva is működik: a compliance-ítélet szabályai határozzák meg, mely dokumentumokban
keressen a `collect_rule_evidence`. Így a válasz akkor is idézni tudja a szabályzat szövegét, ha a kérdés
megfogalmazása alapján az nem került volna elő.

### RAG alrendszer (algráf)

A [rag/graph.py](../../packages/api/src/govassist/api/rag/graph.py) egy **külön fordított** LangGraph-gráf
(`rag_graph`): `retrieve` → `grade_documents` → (`rewrite_query` → `retrieve`) | vége. Saját állapota
van, és szűk a szerződése:

- **bemenet:** `{"question": str}`;
- **kimenet:** `documents` (releváns darabok metaadatokkal és távolsággal), `rewrites_used`, `steps`,
  `no_relevant_sources`.

A fő workflow a `research_subtask` csomópontból hívja; a csomópontjai **nem számítanak bele** a fő gráf
8 csomópontjába. Önállóan is futtatható:

```bash
uv run python -m govassist.api.rag.graph "Which region may we host customer data in?"
```

A relevancia két lépésben dől el:

1. **Távolsági kapu:** a 0,75 koszinusz-távolságnál messzebbi darab LLM-hívás nélkül irreleváns. A
   témán kívüli kérdés így grading-hívásba sem kerül.
2. **Egyetlen LLM-hívás** értékeli a maradékot, igen/nem listával.

Az értékelés mindig az eredeti kérdéshez mér, sosem az átírt lekérdezéshez. Így egy általánosabbá vált
lekérdezés nem tehet „relevánssá” egy témán kívüli darabot.

## Technikai megvalósítás és UI

### Modellválasztás

Fizetős API nincs: a modell **`qwen3.5:9b`**, helyben, Ollamán futtatva ([llm.py](../../packages/api/src/govassist/api/llm.py)).
Minden csomópont egyetlen absztrakción, a `BaseLLM`-en keresztül éri el. Az absztrakció három hívásformát
ad:

- szabad szöveg (`invoke`);
- az Ollama JSON-sémájához kötött strukturált válasz (`invoke_structured`);
- tool-hívás (`invoke_tool`).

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

A tesztek nem igényelnek modellt: egy determinisztikus teszt-dublőr ([tests/support/dummy_llm.py](../../tests/support/dummy_llm.py))
ugyanazt a `BaseLLM` interfészt valósítja meg, így a teljes tesztkészlet hálózat nélkül fut.

### Felhasználói felület (Streamlit)

A [Streamlit oldal](../../packages/ui/src/govassist/ui/app.py) a `POST /ask/stream` végpontot olvassa: az
API minden lefutott csomópont után egy NDJSON-sort küld. Egy válaszban a következők látszanak:

- az **„Agent steps” panel**, amely élőben töltődik: minden lépés státusszal és időtartammal, a
  részfeladatok alatt a RAG algráf saját lépéseivel (keresés, értékelés, átírás);
- a **válasz** forrásmegjelöléssel és a megválaszolatlan részfeladatok listájával;
- a **compliance ítélet** a modell által választott argumentumokkal és szabályonkénti táblázattal
  (szabály, eredmény, indoklás, forrás);
- a **források** dokumentumtípus, fájl és szakasz szerint.

Az oldalsávon az LLM állapota és példakérdések láthatók; az első példa a fenti tipikus esetet (a
demókérdést) futtatja. A UI csak HTTP-n beszél az API-val, backend-kódot nem importál.

### Futtatási környezet

A megoldás konténerizált:

- **[Dockerfile](../../Dockerfile):** egy fájl, komponensenként egy target (`ingest`, `api`, `ui`), a
  `uv.lock` alapján telepítve. Az embedding modell az image-be van sütve. A futtatási image-ek nem root
  felhasználóval futnak, az alap image-ek digest szerint rögzítettek.
- **[docker-compose.yml](../../docker-compose.yml):** a teljes stack, a saját LLM-jével együtt.

| Szolgáltatás | Szerepe |
|---|---|
| `ollama` | helyi LLM-szerver (`OLLAMA_NUM_PARALLEL=4`) |
| `ollama-pull` | egyszeri feladat: letölti a modellt |
| `ingest` | egyszeri feladat: felépíti vagy frissíti az indexet, az API előtt fut |
| `api` | FastAPI backend (`:8000`, csak a compose-hálózaton) |
| `ui` | Streamlit frontend (<http://localhost:8501>) |
| `mlflow` | opcionális, `analytics` profil: az értékelési futások böngészése (<http://localhost:5001>) |
| `structurizr` | opcionális, `docs` profil: az architektúra-dokumentáció (<http://localhost:8080>) |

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

## Leadandók

| Leadandó | Hol |
|---|---|
| A teljes forráskód Git repozitóriumban | `packages/` (4 uv workspace csomag), `benchmarks/`, `tests/` |
| Dockerfile és docker-compose.yml | [Dockerfile](../../Dockerfile), [docker-compose.yml](../../docker-compose.yml) |
| README: a probléma és a célkitűzés | [README](../../README.md), „Problem” fejezet |
| README: architektúra és tervezési döntések | „Architecture” és „Design decisions” fejezet; részletesen: [docs/architecture](../architecture/workspace.dsl), döntési napló: [decisions](../architecture/decisions/) |
| README: értékelési és teljesítményteszt-eredmények | „Evaluation results” és „Load-test results” fejezet |
| README: telepítési és futtatási útmutató | „Run” és „LLM setup and trade-offs” fejezet |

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

  Az indoklás a [döntési naplóban](../architecture/decisions/) olvasható.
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
