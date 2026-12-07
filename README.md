# CNN-APP™ — Enterprise Digit Recognition Infrastructure

> **Deset číslic. Čtyři konvoluční vrstvy. Nula důvodů, proč by dokumentace měla být tak dlouhá.**

![Python](https://img.shields.io/badge/Python-3.12-blue) ![TensorFlow](https://img.shields.io/badge/TensorFlow-CPU-orange) ![MNIST](https://img.shields.io/badge/MNIST-99.40%25-brightgreen) ![Scope](https://img.shields.io/badge/Scope-0%E2%80%939-purple) ![Complexity](https://img.shields.io/badge/Complexity-unnecessarily_enterprise-red)

**Verze:** 2.0 | **Stav:** funkční školní projekt | **Klasifikace dokumentu:** zcela zbytečně rozsáhlý

> [!NOTE]
> Technické údaje jsou skutečné. Korporátní názvosloví, organizační struktura a strategické ambice jsou satira. Projekt je školní aplikace, nikoli certifikovaná infrastruktura pro kritické systémy.

## Obsah

- [1. Executive summary](#1-executive-summary)
- [2. Mise a rozsah](#2-mise-a-rozsah)
- [3. Historie vývoje](#3-historie-vývoje)
- [4. Instalace](#4-instalace)
- [5. Provozní manuál](#5-provozní-manuál)
- [6. Architektura systému](#6-architektura-systému)
- [7. Dataset a datová strategie](#7-dataset-a-datová-strategie)
- [8. Anatomie neuronové sítě](#8-anatomie-neuronové-sítě)
- [9. Trénovací protokol](#9-trénovací-protokol)
- [10. Zpracování kresby](#10-zpracování-kresby)
- [11. Výsledky a KPI](#11-výsledky-a-kpi)
- [12. Analýza rizik](#12-analýza-rizik)
- [13. Troubleshooting](#13-troubleshooting)
- [14. Bezpečnost a governance](#14-bezpečnost-a-governance)
- [15. Roadmapa](#15-roadmapa)
- [16. FAQ](#16-faq)
- [17. Závěr a původ projektu](#17-závěr-a-původ-projektu)

## 1. Executive summary

CNN-APP je lokální systém klasifikace ručně psaných číslic využívající hluboké učení. Uživatel nakreslí číslici, systém ji převede do standardizované reprezentace a neuronová síť vybere jednu z deseti tříd.

Jinými slovy: nakreslíš devítku a počítač se pokusí říct devět. K dosažení tohoto strategického cíle bylo nasazeno 468 106 parametrů, několik knihoven a přibližně čtrnáct minut trénování na školním počítači.

Původní verze dosáhla 99,04 % na MNIST, ale měla problémy s některými kresbami myší. V2 řeší nejen architekturu modelu, ale také rozdíl mezi trénovacími daty a uživatelským vstupem. Výsledná testovací přesnost činí 99,40 %.

## 2. Mise a rozsah

### Strategické cíle

- Rozpoznat číslice 0–9.
- Naučit se pracovat s Keras, TensorFlow a CNN.
- Umožnit lokální trénování a následné použití modelu.
- Minimalizovat počet incidentů, při kterých se nula identifikuje jako devítka.
- Nevytvořit Kubernetes cluster pro aplikaci se dvěma tlačítky.

### Mimo rozsah

Systém nerozpoznává slova, celé rovnice, více číslic současně, CIFAR-10, hieroglyfy ani důvody, proč uživatel nakreslil sedmičku. Neobsahuje cloud, REST API, blockchain, autentizaci ani mikroslužby. Tyto funkce byly strategicky vynechány, protože nejsou potřeba.

## 3. Historie vývoje

| Verze | Obsah | Stav |
|---|---|---|
| v0.0 | Výchozí kód ze zadání učitele | Historický základ |
| v1.0 | Úprava vstupní vrstvy, ukládání modelu, skóre predikce, kreslení kliknutím | Funkční, ale citlivá na kresbu |
| v2.0 | Hlubší CNN, augmentace, nové předzpracování a GUI | Aktuální |

V1 nebyla katastrofa. Její přesnost na MNIST byla vysoká. Jen se ukázalo, že testovací dataset a člověk s myší nejsou stejná věc. Tento objev byl interně klasifikován jako incident **ZERO-IS-NINE**.

Historie Git obsahuje samostatné změny modelu a grafické aplikace. Nejde o dvě samostatně měřené experimentální varianty; uvedené výsledky V2 patří kompletní verzi.

## 4. Instalace

### Požadavky

Python 3.12 byl použit na školním Ubuntu. Potřebuješ TensorFlow CPU, Pillow, NumPy, funkční Tkinter, grafickou relaci a internet pro první instalaci a stažení datasetu. GPU ani sudo nejsou nutné, pokud je dostupné virtuální prostředí a Tkinter.

```bash
git clone https://github.com/Shyzuk0/CNN-APP.git
cd CNN-APP
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import tkinter; print('Tkinter OK')"
python mnist.py
```

Na Windows se prostředí aktivuje například v PowerShellu pomocí `.\.venv\Scripts\Activate.ps1`.

### Proč virtuální prostředí?

Ubuntu může odmítnout globální instalaci balíčků chybou `externally-managed-environment` (PEP 668). Virtuální prostředí odděluje závislosti projektu od systémového Pythonu. Školní počítač tak nemusí být obětován ve jménu rozpoznávání osmičky.

## 5. Provozní manuál

1. Spusť `python mnist.py`.
2. Pokud model neexistuje, počkej na trénink.
3. Nakresli jednu číslici černou čarou.
4. Klikni na **Předpovědět**.
5. Prohlédni si výsledek, skóre všech tříd a náhled vstupu.
6. Klikni na **Smazat** a pokračuj.

### Životní cyklus modelu

V2 hledá soubor `mnist_model_v2.keras` vedle `mnist.py`. Pokud existuje, načte jej bez nového trénování. Jinak spustí trénink a uloží nejlepší checkpoint podle validační přesnosti.

Pro nový trénink lze stávající model bezpečně odložit:

```bash
mv mnist_model_v2.keras mnist_model_v2.backup.keras
python mnist.py
```

Tento krok je volitelný. Není nutné trénovat neuronovou síť pokaždé, když chceš nakreslit trojku.

## 6. Architektura systému

```mermaid
flowchart TD
    A[MNIST dataset] --> B[Normalizace a rozdělení dat]
    B --> C[Augmentace při tréninku]
    C --> D[CNN]
    D --> E[Nejlepší checkpoint]
    E --> F[Vyhodnocení na testovacích datech]
    E --> G[Inference]
    H[Člověk a myš] --> I[Tkinter a Pillow]
    I --> J[Ořez, změna velikosti, centrování]
    J --> G
    G --> K[Softmax a argmax]
    K --> L[Výsledek a skóre]
```

| Komponenta | Odpovědnost |
|---|---|
| `mnist.py` | Načtení dat, definice modelu, trénink, checkpoint, evaluace |
| `drawapp.py` | GUI, kreslení, předzpracování, inference |
| `requirements.txt` | Závislosti |
| `.gitignore` | Ochrana repozitáře před virtuálním prostředím a generovanými soubory |
| `README.md` | Dokumentace, která se vymkla kontrole |

Architektura je monolitická. Obě části běží v jednom procesu. Komunikace mezi nimi nevyžaduje síťový protokol, message broker ani schválení architektonické komise.

## 7. Dataset a datová strategie

MNIST obsahuje 60 000 trénovacích a 10 000 testovacích obrázků. Každý obrázek má 28 × 28 pixelů v odstínech šedi. Třídy jsou celá čísla 0 až 9.

Z trénovací části se 10 % používá pro validaci: 54 000 obrázků pro učení, 6 000 pro validaci. Testovací sada zůstává oddělená od tréninku.

Vstup se rozšíří o jeden kanál a normalizuje:

```text
(N, 28, 28) -> (N, 28, 28, 1)
x_normalized = x / 255
```

V1 používá one-hot encoding a categorical crossentropy. V2 používá celočíselné popisky a sparse categorical crossentropy. Oba přístupy řeší stejný klasifikační problém.

CIFAR-10 je zmíněn ve školním zadání, ale tento projekt jej nepoužívá. Přidání psa mezi číslice by zásadně narušilo strategii produktu.

## 8. Anatomie neuronové sítě

### Přehled V2

| Vrstva | Výstup bez batch dimenze | Parametry |
|---|---|---:|
| Augmentace (3 vrstvy) | 28 × 28 × 1 | 0 |
| Conv2D, 32 filtrů | 28 × 28 × 32 | 288 |
| BatchNormalization + ReLU | 28 × 28 × 32 | 128 |
| Conv2D, 32 filtrů | 28 × 28 × 32 | 9 248 |
| MaxPooling + Dropout 0,15 | 14 × 14 × 32 | 0 |
| Conv2D, 64 filtrů | 14 × 14 × 64 | 18 432 |
| BatchNormalization + ReLU | 14 × 14 × 64 | 256 |
| Conv2D, 64 filtrů | 14 × 14 × 64 | 36 928 |
| MaxPooling + Dropout 0,25 | 7 × 7 × 64 | 0 |
| Flatten | 3 136 | 0 |
| Dense, ReLU | 128 | 401 536 |
| Dropout 0,35 | 128 | 0 |
| Dense, Softmax | 10 | 1 290 |
| **Celkem** | | **468 106** |

Trénovatelných parametrů je 467 914, netrénovatelných 192. Dense vrstva obsahuje přibližně 86 % všech parametrů. Evidentně bylo nutné vybudovat celé administrativní oddělení pro kombinování příznaků.

### Konvoluce

Filtr 3 × 3 se posouvá přes vstup a počítá vážený součet lokálních hodnot. Síť se učí detekovat užitečné příznaky, například hrany a jejich kombinace. `padding='same'` zachovává prostorové rozměry při konvoluci se stride 1.

### ReLU, pooling a normalizace

ReLU je funkce `max(0, x)`. MaxPooling vybírá maxima z oblastí 2 × 2 a snižuje prostorové rozměry. BatchNormalization normalizuje aktivace a používá naučené škálování a posun. Dropout při tréninku náhodně deaktivuje část aktivací; při predikci je vypnutý.

### Softmax

Pro logity `z` platí:

```math
p_i = \frac{e^{z_i}}{\sum_{j=0}^{9} e^{z_j}}
```

Výsledná skóre mají součet přibližně 1. `argmax` vybere nejvyšší skóre. Skóre 100 % po zaokrouhlení není důkaz absolutní správnosti ani matematická záruka, že uživatel skutečně nakreslil devítku.

## 9. Trénovací protokol

| Nastavení | V1 | V2 |
|---|---|---|
| Optimizer | Adam | Adam |
| Loss | categorical crossentropy | sparse categorical crossentropy |
| Batch size | 64 | 128 |
| Maximum epoch | 5 | 20 |
| Validace | 10 % | 10 % |
| Augmentace | Ne | Ano |

### Augmentace

V2 používá `RandomRotation(0.06)` (přibližně ±21,6°), `RandomTranslation(0.10, 0.10)` a `RandomZoom(0.15)`. Transformace jsou náhodné při tréninku a neaktivní při běžné inferenci. Prázdné oblasti se vyplňují konstantou. Model se tak učí větší variabilitě vstupů bez nutnosti ručně nakreslit dalších šedesát tisíc číslic.

### Callbacky

- `ModelCheckpoint`: ukládá model při zlepšení `val_accuracy`.
- `ReduceLROnPlateau`: sleduje `val_loss`, patience 2, faktor 0,5.
- `EarlyStopping`: sleduje `val_loss`, patience 5.

Checkpoint a zastavení tréninku sledují odlišné metriky. Po tréninku se explicitně načítá uložený checkpoint, nikoli automaticky poslední epocha.

V zaznamenaném běhu skončil trénink po 16 epochách. Nejvyšší validační přesnost byla 99,25 % v epoše 11. Learning rate klesl z 0,001 na 0,0000625. Jedna epocha trvala přibližně 52 sekund. V1 trvala přibližně 46 sekund celkem; V2 přibližně 14 minut. Výkon závisí na hardwaru.

## 10. Zpracování kresby

Původní V1 zmenšovala celé plátno 280 × 280 na 28 × 28. Pokud byla číslice malá nebo mimo střed, její reprezentace se lišila od MNIST.

V2 používá následující pipeline:

1. Tkinter zobrazuje kresbu, Pillow současně uchovává její rastrovou kopii.
2. Tahy jsou spojovány čarami; poloměr štětce je 10 pixelů.
3. Inverze barev vytvoří světlou číslici na černém pozadí.
4. `getbbox()` určí oblast obsahující kresbu. Prázdný vstup je odmítnut.
5. Oblast se ořízne a její delší strana se přepočítá na 20 pixelů při zachování poměru stran.
6. Lanczos resampling zmenší kresbu.
7. Výsledek se vloží do černého obrazu 28 × 28.
8. Vypočítá se intenzitně vážené těžiště a obraz se posune směrem ke středu (13,5; 13,5).
9. Vstup se normalizuje a přetvaruje na `(1, 28, 28, 1)`.
10. Model vrátí deset skóre; GUI zobrazí výsledek a zvětšený náhled.

Těžiště lze zapsat jako:

```math
c_x=\frac{\sum_{x,y}xI(x,y)}{\sum_{x,y}I(x,y)},\qquad c_y=\frac{\sum_{x,y}yI(x,y)}{\sum_{x,y}I(x,y)}
```

Toto je matematicky sofistikovaný způsob, jak říct: dej tu číslici doprostřed.

## 11. Výsledky a KPI

Naměřené hodnoty pocházejí ze školního běhu aplikace, nikoli z marketingového oddělení.

| Metrika | V1 | V2 | Změna |
|---|---:|---:|---:|
| Testovací přesnost | 99,04 % | **99,40 %** | +0,36 procentního bodu |
| Testovací loss | 0,0315 | **0,0204** | −35,24 % |
| Chybné klasifikace (z 10 000) | 96 | **60** | −37,5 % |
| Parametry | 121 930 | 468 106 | přibližně 3,84× |
| Dokončené epochy | 5 | 16 | +11 |

```text
Chybné klasifikace (méně je lépe)
V1 | ████████████████████████ 96
V2 | ███████████████          60
```

Relativní snížení počtu chyb: `(96 - 60) / 96 = 0.375`.

### Praktická validace

Uživatel oznámil výrazné zlepšení rozpoznávání vlastních kreseb. V logu V2 se objevují mimo jiné predikce 0 se skóre 100,00 % a 9 se skóre 99,90 %. Log však neobsahuje skutečné popisky všech nakreslených číslic, takže z něj nelze vypočítat přesnost na uživatelském rukopisu.

Výsledky jsou z jednotlivých běhů, bez opakovaných seedů, intervalů spolehlivosti a ablační studie. Nelze přesně určit, jak velký podíl zlepšení připadá na každou změnu. Vědecká rada zatím nepovolila tvrzení o vyřešení všech problémů lidstva.

## 12. Analýza rizik

| Riziko | Dopad | Mitigace |
|---|---|---|
| Nula se klasifikuje jako devítka | Reputační katastrofa v rozsahu jedné číslice | Lepší preprocessing a augmentace |
| Prázdné plátno | Nesmyslná predikce | Kontrola bounding boxu |
| Příliš dlouhý trénink | Uživatel se začne nudit | Checkpoint a early stopping |
| Více číslic na plátně | Výsledek mimo rozsah | Kreslit jednu číslici |
| Model chybí | Nový trénink | Ukládání modelu |
| Uživatel očekává 100% přesnost | Nerealistické očekávání | Dokumentace a zdravý rozum |
| README přeroste samotný projekt | Již nastalo | Akceptace rizika |

### SLA a incident management

SLA není definováno. Aplikace běží, dokud běží Python a uživatel nezavře okno. Při incidentu je doporučeno stisknout **Smazat**, nakreslit číslici znovu a případně zkontrolovat náhled. Eskalační komise sestává z uživatele a jeho terminálu.

## 13. Troubleshooting

| Problém | Řešení |
|---|---|
| `externally-managed-environment` | Aktivovat `.venv` a instalovat uvnitř něj |
| `No module named tkinter` | Ověřit dostupnost Tkinteru; na spravovaném PC kontaktovat správce |
| `No module named tensorflow` | Ověřit aktivní prostředí a instalaci requirements |
| oneDNN / CPU informační výpisy | Obvykle nejde o chybu, pokud program pokračuje |
| Dataset se nestáhne | Ověřit připojení a dostupnost zdroje |
| GUI se neotevře | Ověřit grafickou relaci a `python -m tkinter` |
| Model predikuje nesprávně | Zkontrolovat náhled, nakreslit jednu jasnou číslici |
| Git odmítá heslo | Použít PAT nebo jinou podporovanou autentizaci |

Diagnostika:

```bash
python --version
python -m pip show tensorflow-cpu pillow numpy
python -m tkinter
git status
```

## 14. Bezpečnost a governance

Aplikace nemá vlastní server ani síťové API. Kresby se zpracovávají v paměti a aktuální implementace je automaticky neukládá. První načtení MNIST může vyžadovat síťové připojení. Model je uložen lokálně.

Do Git repozitáře nepatří virtuální prostředí, cache, modely ani přihlašovací tokeny. Na školním počítači je vhodné po dokončení práce zrušit dočasný PAT a odhlásit se z GitHubu. Načítej pouze důvěryhodné modelové soubory.

### Organizační struktura (fiktivní)

| Oddělení | Odpovědnost |
|---|---|
| Department of Convolutional Affairs | Konvoluce |
| Office of Numerical Integrity | Dohled nad číslicemi 0–9 |
| Strategic Mouse Operations | Kreslení |
| Bureau of Tensor Reshaping | Přidávání dimenze o velikosti 1 |
| Documentation Oversight Committee | Zjevně selhalo |

Žádné z uvedených oddělení reálně neexistuje. Všechna mají stejný rozpočet: nula korun.

## 15. Roadmapa

Následující body jsou pouze návrhy, nikoli implementované funkce:

- V3: sběr označených uživatelských kreseb a dotrénování modelu.
- Confusion matrix a metriky po jednotlivých třídách.
- Opakované experimenty s pevnými seedy a porovnání vlivu augmentace a preprocessingu.
- Automatické testy prázdného vstupu, rozměrů a normalizace.
- Volitelný export modelu pro jiné platformy.
- V4 Enterprise: přidání jedenácté číslice, jakmile ji schválí matematická komunita (satira).

## 16. FAQ

**Proč 468 tisíc parametrů na deset číslic?** Protože model se učí příznaky z obrazových dat. Počet výstupních tříd není počet potřebných vah.

**Proč není trénovací přesnost V2 vyšší než testovací?** Trénink používá augmentaci a dropout, které úlohu ztěžují; při evaluaci jsou neaktivní. Metriky proto nejsou přímo srovnatelné.

**Je 99,40 % přesnost na mém rukopisu?** Ne. Jde o testovací sadu MNIST.

**Může model rozpoznat číslo 42?** Ne jako celek. Architektura má deset tříd a očekává jednu číslici. Odpověď na život, vesmír a vůbec všechno zatím není podporována.

**Potřebuji GPU?** Ne. Projekt byl úspěšně trénován pomocí TensorFlow CPU.

**Je nutný internet při každém spuštění?** Ne, pokud jsou závislosti a model již lokálně dostupné.

**Proč není projekt rozdělen do mikroslužeb?** Protože funkce `predict()` nemusí absolvovat cestu přes tři datová centra, aby vrátila číslo 7.

**Je dokumentace delší než zdrojový kód?** Ano. Tento problém je nyní dokumentován, čímž se dále zhoršil.

## 17. Závěr a původ projektu

Projekt vznikl z výchozího kódu poskytnutého učitelem. Následné úpravy byly vytvořeny s pomocí AI a prakticky testovány studentem na školním počítači. Git historie zachovává původní zadání a postupné změny. Naměřené výsledky ukazují zlepšení na MNIST i subjektivně lepší použitelnost při kreslení myší.

---

**CNN-APP™ — Turning pixels into integers since 2026.**

*No microservices were harmed in the making of this project. The README, however, was not so fortunate.*
