"""
hack_utils.py - shared code for the African SLM Tool-Calling Hackathon.

Put this file next to the notebooks (e.g. in Google Drive: MyDrive/slm_hackathon/).
Everything here is plain Python (no GPU needed) so it can be unit-tested on a laptop.

Sections
  1. Data loading
  2. Official-style scorer
  3. Prompts + output parsing
  4. Verifier  (rule-based sanity checks derived from the dataset README)
  5. Entity-swap augmentation (label-preserving)
  6. Submission writer
"""
from __future__ import annotations

import copy
import json
import random
import re
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

REPO_RAW = "https://raw.githubusercontent.com/aims-ai-research-foundations/airf-slm-tool-calling-hackathon/main/data"


# ----------------------------------------------------------------------------
# 1. DATA LOADING
# ----------------------------------------------------------------------------
def download_data(data_dir="data", names=("tools.json", "train.jsonl", "dev.jsonl", "sample_submission.json", "test.jsonl")):
    """Download the latest files. test.jsonl 404s until the organisers release it - that is fine."""
    data_dir = Path(data_dir)
    data_dir.mkdir(exist_ok=True, parents=True)
    got = []
    for name in names:
        try:
            urllib.request.urlretrieve(f"{REPO_RAW}/{name}", data_dir / name)
            got.append(name)
        except Exception as e:  # noqa: BLE001
            print(f"  (skipped {name}: {e})")
    print("downloaded:", got)
    return data_dir


def read_jsonl(path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def calls_of(answer) -> list[dict]:
    return answer if isinstance(answer, list) else [answer]


def answer_of(row: dict):
    """Training row -> answer (a call dict or a list of call dicts)."""
    return row["tool_calls"] if "tool_calls" in row else {"tool": row["tool"], "parameters": row["parameters"]}


def load_all(data_dir="data"):
    data_dir = Path(data_dir)
    tools = {t["name"]: t for t in json.loads((data_dir / "tools.json").read_text())}
    train = [dict(r, answer=answer_of(r)) for r in read_jsonl(data_dir / "train.jsonl")]
    dev = read_jsonl(data_dir / "dev.jsonl")
    test = read_jsonl(data_dir / "test.jsonl") if (data_dir / "test.jsonl").exists() else None
    return tools, train, dev, test


# ----------------------------------------------------------------------------
# 2. OFFICIAL-STYLE SCORER (mirrors the rules in the README)
# ----------------------------------------------------------------------------
def normalise(value):
    """Numbers -> float. Text -> lowercase, no punctuation, single spaces."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", value.lower())).strip()
    return value


def canonical(answer):
    """Comparable form: tuple of (tool, sorted non-null normalised params). None if malformed."""
    try:
        return tuple(
            (c["tool"], tuple(sorted((k, normalise(v)) for k, v in c["parameters"].items() if v is not None)))
            for c in calls_of(answer)
        )
    except (TypeError, KeyError, AttributeError):
        return None


def is_correct(pred, gold) -> bool:
    cp = canonical(pred)
    return cp is not None and cp == canonical(gold)


def score_predictions(preds: dict, examples: list[dict]) -> dict:
    """Exact-match accuracy overall and per meta.category / meta.kind (examples need an 'answer')."""
    by = defaultdict(list)
    for ex in examples:
        ok = is_correct(preds.get(ex["id"]), ex["answer"])
        by["overall"].append(ok)
        if "meta" in ex:
            by["cat:" + ex["meta"]["category"]].append(ok)
            by["kind:" + ex["meta"]["kind"]].append(ok)
    return {k: sum(v) / len(v) for k, v in by.items()}


# ----------------------------------------------------------------------------
# 3. PROMPTS + PARSING
# ----------------------------------------------------------------------------
INSTRUCTION_V1 = "Reply with a JSON list of the tool calls for the request, with null for values not given.\nTools:\n"

INSTRUCTION_V2 = (
    "Reply with a JSON list of the tool calls for the request. Use only values stated in the request; "
    "use null for anything not stated.\n"
    "Rules: amounts are numbers (5k=5000). Currency is an ISO code, only if written with the amount, else null. "
    "Phone and meter numbers are digits only. Dates: today, tomorrow, a lowercase weekday, or 'D Month'. "
    "Times are 24-hour HH:MM. Recipient is the name only, without titles. "
    "One call per action, in the order asked.\nTools:\n"
)

INSTRUCTIONS = {"v1": INSTRUCTION_V1, "v2": INSTRUCTION_V2}


def signature(name: str, tools: dict) -> str:
    return f"{name}({', '.join(f'{p}: {t}' for p, t in tools[name]['parameters'].items())})"


def build_prompt(example: dict, tools: dict, tokenizer, version: str = "v1") -> str:
    sigs = [signature(n, tools) for n in example["tools"]]
    messages = [
        {"role": "system", "content": INSTRUCTIONS[version] + "\n".join(sigs)},
        {"role": "user", "content": example["request"]},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def target_text(answer) -> str:
    return json.dumps(calls_of(answer), ensure_ascii=False) + "<end_of_turn>"


def parse(text: str):
    """First JSON value found in the model's text, or None. A list of one call becomes that call."""
    text = text.split("<end_of_turn>")[0]
    starts = [i for i in (text.find("["), text.find("{")) if i >= 0]
    try:
        value = json.JSONDecoder().raw_decode(text, min(starts))[0] if starts else None
    except json.JSONDecodeError:
        return None
    return value[0] if isinstance(value, list) and len(value) == 1 else value


# ----------------------------------------------------------------------------
# 4. VERIFIER - cheap deterministic checks taken from data/README.md rules
#    Use 1: error analysis.  Use 2: choose between several candidate answers.
# ----------------------------------------------------------------------------
_UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen".split())}
_TENS = {w: 10 * (i + 2) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
_SCALES = {"hundred": 100, "thousand": 1000, "million": 1_000_000}
_MULT = {"k": 1_000, "thousand": 1_000, "m": 1_000_000, "mil": 1_000_000, "million": 1_000_000}


def word_numbers(text: str) -> set[float]:
    """'two hundred thousand' -> {200000}. Finds every run of number words."""
    out, cur, total, in_run = set(), 0, 0, False
    for w in re.findall(r"[a-z]+|[^\sa-z-]", text.lower()):  # whitespace and hyphens never end a run
        if w in _UNITS:
            cur += _UNITS[w]; in_run = True
        elif w in _TENS:
            cur += _TENS[w]; in_run = True
        elif w == "hundred" and in_run:
            cur = max(cur, 1) * 100
        elif w in ("thousand", "million") and in_run:
            total += max(cur, 1) * _SCALES[w]; cur = 0
        elif w == "and" and in_run:
            continue
        else:
            if in_run:
                out.add(float(total + cur))
            cur, total, in_run = 0, 0, False
    if in_run:
        out.add(float(total + cur))
    return out


_NUM_RE = re.compile(r"(?<![\d.,])(\d{1,3}(?:[,\s]\d{3})+|\d+)(?:\.(\d+))?\s?(k|m|mil|million|thousand)?(?![a-z0-9])", re.I)


def number_candidates(text: str) -> set[float]:
    """Every amount a request could plausibly state: 5k, 5,000, 1.5 million, 'five thousand', 50 000 ..."""
    cands = set(word_numbers(text))
    for m in _NUM_RE.finditer(text):
        raw = re.sub(r"[,\s]", "", m.group(1)) + ("." + m.group(2) if m.group(2) else "")
        try:
            base = float(raw)
        except ValueError:
            continue
        cands.add(base)
        if m.group(3):
            cands.add(base * _MULT[m.group(3).lower()])
    # also accept the plain digit group on its own (e.g. 'K50' / 'R200' / '2GB bundle for 1,000')
    for m in re.finditer(r"\d+(?:\.\d+)?", text):
        cands.add(float(m.group(0)))
    return cands


ISO = {"NGN", "GHS", "KES", "UGX", "TZS", "RWF", "ZAR", "ZMW", "ETB", "USD", "EUR", "GBP"}
CURRENCY_CUES = {  # regexes for the *written forms* listed in data/README.md (matched case-insensitively)
    "NGN": r"naira|₦|\bngn\b|\bn\s?\d",
    "GHS": r"cedi|gh₵|₵|\bghc\b|\bghs\b",
    "KES": r"kenya(n)? shilling|\bksh|\bkes\b|\bbob\b",
    "UGX": r"ugandan? shilling|\bugx\b|\bush\b",
    "TZS": r"tanzania(n)? shilling|\btsh|\btzs\b",
    "RWF": r"rwanda(n)? franc|\brwf\b|\bfrw\b",
    "ZAR": r"\brand\b|\bzar\b|\br\s?\d",
    "ZMW": r"kwacha|\bzmw\b|\bk\s?\d",
    "ETB": r"\bbirr|\betb\b",
    "USD": r"dollar|\$|\busd\b|\bbucks\b",
    "EUR": r"euro|€|\beur\b",
    "GBP": r"pound|£|\bgbp\b|\bquid\b",
}
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
TEXT_FIELDS = {"recipient", "provider", "network", "crop", "location", "task"}
_DATE_RE = re.compile(r"^(today|tomorrow|" + "|".join(WEEKDAYS) + r"|\d{1,2} (" + "|".join(MONTHS) + r"))$")
_TIME_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


def _norm_text(s: str) -> str:
    return normalise(s)


def check_call(request: str, call: dict, tools: dict, offered: list[str]) -> tuple[list[str], list[str]]:
    """Returns (hard_issues, soft_flags). Hard issues should never occur on a correct answer."""
    hard, soft = [], []
    if not isinstance(call, dict) or not isinstance(call.get("parameters"), dict):
        return ["malformed_call"], soft
    tool, params = call.get("tool"), call["parameters"]
    if tool not in tools:
        return ["unknown_tool"], soft
    if tool not in offered:
        hard.append("tool_not_offered")
    schema = tools[tool]["parameters"]
    if set(params) != set(schema):
        hard.append("param_keys")
    rq_norm, rq_digits = _norm_text(request), re.sub(r"[\s\-()]", "", request)
    for p, v in params.items():
        if v is None:
            continue
        if p in TEXT_FIELDS:
            if not isinstance(v, str) or _norm_text(v) not in rq_norm:
                hard.append(f"{p}_not_in_request")
        elif p == "amount":
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                hard.append("amount_not_number")
            elif float(v) not in number_candidates(request):
                hard.append("amount_not_in_request")
        elif p in ("phone", "meter_number"):
            if not isinstance(v, str) or not re.fullmatch(r"\+?\d+", v):
                hard.append(f"{p}_format")
            elif v not in rq_digits:
                hard.append(f"{p}_not_in_request")
        elif p in ("currency", "from_currency", "to_currency"):
            if v not in ISO:
                hard.append(f"{p}_not_iso")
            elif not re.search(CURRENCY_CUES[v], request, re.I):
                soft.append(f"{p}_no_cue")
        elif p == "date":
            if not isinstance(v, str) or not _DATE_RE.match(v):
                hard.append("date_format")
        elif p == "time":
            if not isinstance(v, str) or not _TIME_RE.match(v):
                hard.append("time_format")
            else:
                hh, mm = int(v[:2]), int(v[3:])
                hour_ok = re.search(rf"(?<!\d)0?({hh}|{hh % 12 or 12})(?!\d)", request) or re.search(r"noon|midday|twelve", request, re.I)
                min_ok = mm == 0 or re.search(rf"{mm:02d}", request) or re.search(r"half|quarter", request, re.I)
                if not (hour_ok and min_ok):
                    soft.append("time_digits_mismatch")
    # soft semantic flags
    if tool in ("send_money", "buy_electricity_token") and params.get("currency") is None and params.get("amount") is not None:
        if any(re.search(CURRENCY_CUES[c], request, re.I) for c in ISO):
            soft.append("currency_null_but_cue_in_request")
    return hard, soft


def verify(request: str, answer, tools: dict, offered: list[str]) -> tuple[list[str], list[str]]:
    try:
        calls = calls_of(answer)
    except Exception:  # noqa: BLE001
        return ["malformed_answer"], []
    if answer is None or not calls:
        return ["empty_answer"], []
    hard, soft = [], []
    for c in calls:
        h, s = check_call(request, c, tools, offered)
        hard += h
        soft += s
    return hard, soft


# ----------------------------------------------------------------------------
# 5. ENTITY-SWAP AUGMENTATION (label-preserving)
#    Dev/test use NEW names, towns and tasks. Every text label is copied verbatim from the
#    request, so we can replace an entity in the request AND in the label at the same time.
# ----------------------------------------------------------------------------
LEXICON = {
    # NOTE: written from general knowledge, NOT mined from dev/test. drop_dev_overlap() below removes any accidental overlap.
    "names": {
        "NG": "Ifeanyi Folasade Babajide Chiamaka Uchenna Damilola Segun Adaeze Olamide Tobenna Zainab Kelechi Rotimi Nneka Gbenga Halima Ugochukwu Titilayo Musa Ayodele".split(),
        "GH": "Kofi Ama Yaw Abena Kwabena Efua Nana Akosua Fiifi Esi Kojo Adwoa Yaa Papa Selorm Mensima Nii Dzifa Kwesi Araba".split(),
        "KE": "Wambui Kamau Njeri Otieno Wekesa Atieno Mutua Chebet Kiplagat Wafula Nyambura Odhiambo Cherono Kimani Naliaka Barasa Muthoni Kibet Akinyi Waweru".split(),
        "UG": "Namukasa Ssemakula Atim Opio Nabirye Mukasa Akot Odongo Tendo Wasswa Nalubega Lubega Apio Kizza Namatovu Ojok Babirye Kaggwa Aceng Okot".split(),
        "TZ": "Baraka Neema Juma Rehema Salim Zawadi Hamisi Upendo Mrisho Furaha Kassim Amina Ally Witness Said Mwajuma Msafiri Tatu Emmanuel Happiness".split(),
        "RW": "Uwase Habimana Ingabire Niyonzima Mukamana Nshuti Uwimana Habyarimana Mutesi Ndayisenga Kayitesi Bizimana Iradukunda Munyaneza Umutoni Hategeko Ishimwe Nsengimana Uwera Tuyisenge".split(),
        "ZA": "Sipho Lerato Thabo Nomsa Bongani Zanele Pieter Palesa Sizwe Naledi Themba Annelie Kagiso Lindiwe Mandla Busisiwe Tshepo Karabo Jacques Nokuthula".split(),
        "ZM": "Chanda Bwalya Mwila Chilufya Kabwe Mutale Natasha Kelvin Thandiwe Bupe Chola Namwinga Mumba Kapembwa Mpundu Lubinda Musonda Banda Zulu Tembo".split(),
        "ET": "Abebe Tigist Dawit Selam Kebede Mulu Yonas Hiwot Tesfaye Meron Getachew Bethlehem Haile Rahel Mekonnen Almaz Tadesse Eyerusalem Biruk Genet".split(),
    },
    "places": {
        "NG": ["Ikeja", "Surulere", "Enugu", "Kaduna", "Ilorin", "Benin City", "Abeokuta", "Warri", "Uyo", "Jos", "Lekki", "Maiduguri", "Akure", "Onitsha", "Sokoto", "Gwarinpa", "Ajah", "Calabar", "Bauchi", "Yenagoa"],
        "GH": ["Tamale", "Takoradi", "Ho", "Sunyani", "Koforidua", "Tema", "Madina", "Dansoman", "Osu", "Bolgatanga", "Wa", "Techiman", "Nungua", "Kasoa", "Winneba", "Obuasi", "Teshie", "Aflao", "Bantama", "Adenta"],
        "KE": ["Eldoret", "Kisumu", "Nyeri", "Machakos", "Kakamega", "Kitale", "Embu", "Garissa", "Kisii", "Lamu", "Karen", "Rongai", "Ruaka", "Kitengela", "Nanyuki", "Kericho", "Bungoma", "Syokimau", "Kahawa", "Kilifi"],
        "UG": ["Jinja", "Mbale", "Gulu", "Lira", "Masaka", "Kabarole", "Soroti", "Kabale", "Entebbe", "Mukono", "Najjera", "Ntinda", "Busia", "Kasese", "Tororo", "Iganga", "Bwaise", "Makindye", "Luzira", "Nansana"],
        "TZ": ["Arusha", "Mwanza", "Dodoma", "Tanga", "Morogoro", "Iringa", "Kigoma", "Moshi", "Sumbawanga", "Mbezi", "Kinondoni", "Temeke", "Singida", "Musoma", "Tabora", "Bagamoyo", "Mikocheni", "Sinza", "Ubungo", "Kimara"],
        "RW": ["Rubavu", "Huye", "Nyagatare", "Rusizi", "Musanze", "Kimironko", "Remera", "Nyamirambo", "Gisenyi", "Kicukiro", "Rwamagana", "Kayonza", "Gikondo", "Nyanza", "Byumba", "Kabuga", "Ruhango", "Kacyiru", "Gasabo", "Karongi"],
        "ZA": ["Soweto", "Sandton", "Pretoria", "Durban", "Polokwane", "Kimberley", "Rustenburg", "Mamelodi", "Randburg", "Midrand", "Tembisa", "Khayelitsha", "Atteridgeville", "Gqeberha", "Nelspruit", "Pinetown", "Bellville", "Welkom", "Springs", "Soshanguve"],
        "ZM": ["Lusaka", "Ndola", "Kitwe", "Kabwe", "Solwezi", "Chipata", "Mansa", "Kalulushi", "Luanshya", "Mazabuka", "Petauke", "Mufulira", "Chingola", "Kafue", "Monze", "Mkushi", "Nakonde", "Sesheke", "Kasumbalesa", "Matero"],
        "ET": ["Hawassa", "Mekelle", "Dessie", "Adama", "Dire Dawa", "Bole", "Kazanchis", "Sodo", "Gojjam", "Jijiga", "Merkato", "Gelan", "Shashamane", "Woldia", "Ambo", "Asella", "Welkite", "Gambela", "Nekemte", "Axum"],
    },
    "crops": [
        "millet", "yams", "plantain", "cowpeas", "teff", "bananas", "cabbage", "carrots", "green peas", "peppers", "sesame",
        "sunflower", "cocoa", "cashew nuts", "mangoes", "avocados", "pineapples", "okra", "spinach", "kale", "garlic", "ginger",
        "oranges", "tea", "cotton", "tobacco", "lentils", "chickpeas", "pigeon peas", "maize flour", "finger millet", "cocoyam",
    ],
}


def drop_dev_overlap(lexicon: dict, dev_examples: list[dict]) -> dict:
    """Anti-leak guard: remove any lexicon entry that already appears in dev requests, so that the dev score stays an honest
    estimate of generalisation to new names/places (the test set is also 'different from train')."""
    seen = set(re.findall(r"[A-Za-z']+", " ".join(e["request"] for e in dev_examples).lower()))
    clean = copy.deepcopy(lexicon)
    for kind in ("names", "places"):
        for c in clean[kind]:
            clean[kind][c] = [w for w in clean[kind][c] if w.lower() not in seen]
    clean["crops"] = [w for w in clean["crops"] if w.lower() not in seen]
    return clean


def _match_case(original: str, new: str) -> str:
    if original.islower():
        return new.lower()
    if original.isupper() and len(original) > 1:
        return new.upper()
    return new


def swap_entities(ex: dict, lexicon: dict, rng: random.Random, fields=("recipient", "location", "crop"), synthetic_p: float = 0.0, two_word_p: float = 0.0, multi_word_p: float = 0.0):
    """Replace the recipient / location / crop in BOTH the request and the label. Returns a new example or None.
    The result is re-checked with the verifier by the caller."""
    country = ex.get("meta", {}).get("country", "NG")
    new = copy.deepcopy(ex)
    calls = calls_of(new["answer"])
    req, changed = new["request"], False
    pools = {"recipient": lexicon["names"].get(country, []), "location": lexicon["places"].get(country, []), "crop": lexicon["crops"]}
    for field in fields:
        values = sorted({c["parameters"][field] for c in calls if field in c["parameters"] and isinstance(c["parameters"][field], str)})  # sorted: set order differs between runs
        for v in values:
            if field == "recipient" and re.fullmatch(r"\+?\d+", v):
                continue
            pool = [w for w in pools[field] if w.lower() != v.lower()]
            if not pool:
                continue
            repl = fake_word(rng) if (field != "crop" and rng.random() < synthetic_p) else rng.choice(pool).replace("-", " ")
            if field == "location" and multi_word_p > 0 and rng.random() < multi_word_p:  # multi-word places ("Dire Dawa", "Port Dale") must stay whole
                kind = rng.random()
                repl = (f"{rng.choice(_PLACE_PREFIX)} {repl}" if kind < 0.35 else f"{repl} {rng.choice(_PLACE_SUFFIX)}" if kind < 0.7
                        else f"{repl} {fake_word(rng)}")
            if field == "recipient" and two_word_p > 0 and rng.random() < two_word_p:  # full names ("Habimana Bizimana") must stay together
                repl = f"{repl} {rng.choice(lexicon['names'].get(country) or [fake_word(rng)])}"
            pat = re.compile(r"(?<!\w)" + re.escape(v) + r"(?!\w)", re.I)
            if not pat.search(req):
                continue
            req = pat.sub(lambda m: _match_case(m.group(0), repl), req)
            for c in calls:  # update every label that contains the entity (e.g. task 'call Abebe' too)
                for k, val in c["parameters"].items():
                    if isinstance(val, str) and pat.search(val):
                        c["parameters"][k] = pat.sub(lambda m: _match_case(m.group(0), repl), val)
            changed = True
    if not changed:
        return None
    new["request"] = req
    new["answer"] = calls if len(calls) > 1 else calls[0]
    new["id"] = ex["id"] + "-swap"
    return new


# ----------------------------------------------------------------------------
# 6. SUBMISSION WRITER
# ----------------------------------------------------------------------------
def write_submission(preds: dict, examples: list[dict], out_dir=".", zip_name="submission.zip"):
    """predictions.json must contain EVERY id. Unreadable answers get an empty call (scores wrong, but the file stays valid)."""
    empty = {"tool": "", "parameters": {}}
    full = {ex["id"]: (preds.get(ex["id"]) if preds.get(ex["id"]) is not None else empty) for ex in examples}
    out_dir = Path(out_dir)
    p = out_dir / "predictions.json"
    p.write_text(json.dumps(full, ensure_ascii=False))
    with zipfile.ZipFile(out_dir / zip_name, "w") as z:
        z.write(p, arcname="predictions.json")  # must sit at the TOP LEVEL of the zip
    n_bad = sum(1 for ex in examples if preds.get(ex["id"]) is None)
    print(f"{len(full):,} predictions -> {out_dir / zip_name}  ({n_bad} unreadable)")
    return full


# ----------------------------------------------------------------------------
# 7. SHIFT-AWARE VALIDATION SPLIT
#    Random splits LIE here: dev/test use new names, towns and tasks. We hold out whole entities, so the
#    internal validation score mimics the real dev/test shift.
# ----------------------------------------------------------------------------
def entity_disjoint_split(train: list[dict], frac: float = 0.10, seed: int = 0):
    """Hold out `frac` of the distinct recipients, locations and tasks. Any example that mentions a held-out entity goes to
    validation; the rest is the training pool. Returns (train_pool, validation)."""
    rng = random.Random(seed)
    ents = {"recipient": set(), "location": set(), "task": set()}
    for ex in train:
        for c in calls_of(ex["answer"]):
            for f in ents:
                v = c["parameters"].get(f)
                if isinstance(v, str):
                    ents[f].add(normalise(v))
    held = {f: set(rng.sample(sorted(vals), int(len(vals) * frac))) for f, vals in ents.items()}

    def touches(ex):
        return any(
            isinstance(c["parameters"].get(f), str) and normalise(c["parameters"][f]) in held[f]
            for c in calls_of(ex["answer"]) for f in held
        )

    val = [ex for ex in train if touches(ex)]
    pool = [ex for ex in train if not touches(ex)]
    return pool, val


# ----------------------------------------------------------------------------
# 8. SPAN SNAPPING  (deterministic repair of mis-copied names / places)
#    A copy field that is NOT a substring of the request is certainly wrong (0 of 15,000 gold labels break this).
#    So replacing it by the most similar span of the request can only help, never hurt.
# ----------------------------------------------------------------------------
from difflib import SequenceMatcher


def _spans(request: str, max_words: int) -> set[str]:
    toks = list(re.finditer(r"[^\s,;:!?()\"]+", request))
    out = set()
    for i in range(len(toks)):
        for n in range(1, max_words + 1):
            if i + n > len(toks):
                break
            if n > 1 and (request[toks[i + n - 2].end():toks[i + n - 1].start()].strip()
                          or toks[i + n - 2].group().endswith((".", "!", "?"))):  # never join across punctuation / sentences
                break
            s = request[toks[i].start():toks[i + n - 1].end()].strip(".'’\"")
            if s:
                out.add(s)
    return out


def fit_stopwords(examples: list[dict], min_df: float = 0.03) -> frozenset:
    """Words that appear in >= 3% of requests ('please', 'report', 'the'...) are almost never the name/place we want.
    Used only as a soft penalty when snapping."""
    df = Counter()
    for ex in examples:
        df.update(set(normalise(ex["request"]).split()))
    return frozenset(w for w, n in df.items() if n / len(examples) >= min_df)


def snap_value(request: str, value: str, exclude=(), max_words: int = 3, stop=frozenset(), entity: bool = True):
    """Most similar span of the request to `value` -> (score, span). Spans whose normalised form is in `exclude` are skipped."""
    v, best = normalise(value), (0.0, None)
    for s in sorted(_spans(request, max_words)):  # sorted: ties must not depend on set order
        ns = normalise(s)
        if not ns or ns in exclude:
            continue
        words = s.split()
        if entity and len(words) > 1 and any(w[0].islower() and normalise(w) in stop for w in words):
            continue  # "Livingstone and Lusaka" - a multi-word entity contains no common lowercase word
        r = SequenceMatcher(None, v, ns).ratio()
        if s[0].islower() and ns in stop:  # a lowercase very-common word ("please") is not an entity
            r -= 0.3
        if r > best[0]:
            best = (r, s)
    return best


def repair_answer(request: str, answer, min_score: float = 0.0, stop=frozenset()):  # 0.0: the value is already certainly wrong, so any attempt is free
    """Fix copy fields that are not in the request. Returns (new_answer, n_fixed). Untouched if nothing is broken."""
    if answer is None:
        return answer, 0
    try:
        calls = copy.deepcopy(calls_of(answer))
        rq = normalise(request)
        fixed = 0
        for f in ("recipient", "location", "crop", "task", "provider", "network"):
            vals = [c["parameters"].get(f) for c in calls if isinstance(c.get("parameters"), dict)]
            ok = {normalise(v) for v in vals if isinstance(v, str) and normalise(v) in rq}
            for c in calls:
                v = c["parameters"].get(f)
                if isinstance(v, str) and normalise(v) not in rq:
                    score, span = snap_value(request, v, exclude=ok, max_words=8 if f == "task" else 3, stop=stop, entity=f != "task")
                    if span and score >= min_score:
                        c["parameters"][f] = span
                        ok.add(normalise(span))
                        fixed += 1
        return (calls if isinstance(answer, list) else calls[0]), fixed
    except (TypeError, KeyError, AttributeError):
        return answer, 0


def repair_predictions(preds: dict, examples: list[dict], stop=frozenset()):
    out, total = {}, 0
    for ex in examples:
        out[ex["id"]], n = repair_answer(ex["request"], preds.get(ex["id"]), stop=stop)
        total += n
    print(f"repaired {total} copy-field values")
    return out


def cluster_bootstrap_ci(preds: dict, examples: list[dict], n_boot: int = 2000, seed: int = 0):
    """Honest uncertainty for the entity-disjoint validation set: examples sharing an entity are NOT independent, so
    we resample whole entity clusters (first location/recipient/task of each example), not single examples."""
    clusters = defaultdict(list)
    for ex in examples:
        key = next((normalise(c["parameters"][f]) for c in calls_of(ex["answer"]) for f in ("location", "recipient", "task")
                    if isinstance(c["parameters"].get(f), str)), ex["id"])
        clusters[key].append(is_correct(preds.get(ex["id"]), ex["answer"]))
    groups, rng, accs = list(clusters.values()), random.Random(seed), []
    for _ in range(n_boot):
        pick = [rng.choice(groups) for _ in groups]
        accs.append(sum(sum(g) for g in pick) / sum(len(g) for g in pick))
    accs.sort()
    point = sum(sum(g) for g in groups) / sum(len(g) for g in groups)
    return point, accs[int(0.025 * n_boot)], accs[int(0.975 * n_boot)]


# ----------------------------------------------------------------------------
# 9. AUGMENTATION v2: synthetic names/places (teaches CHARACTER-LEVEL copying) + task swaps (teaches task BOUNDARIES)
# ----------------------------------------------------------------------------
_ONSETS = ["b", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "r", "s", "t", "w", "y", "z", "ch", "kw", "mb", "nd", "ng",
           "nk", "sh", "th", "ts", "gw", "ny", "st", "pl", "kp", "mw", "bw", "tw", "sw"]
_VOWELS = ["a", "e", "i", "o", "u", "a", "e", "o", "ia", "ou", "aa", "ie"]
_CODAS = ["", "", "", "n", "m", "r", "s", "k", "ng", "mb", "ngo", "bwo"]
_COMP_A = ["Port", "Mount", "Lake", "New", "Fort", "Saint", "Kings", "Green", "Stel", "Liv", "Kap", "Mar", "Dur", "Pol", "East", "West"]
_COMP_B = ["ville", "town", "stone", "field", "bridge", "ton", "bosch", "berg", "ford", "wood", "mbwo", "gate", "dale", "pool", "burg"]


def fake_word(rng: random.Random) -> str:
    """A pronounceable made-up place/name ('Kaptembwo', 'Mwangita', 'Portdale'). Not from any dataset."""
    if rng.random() < 0.3:
        return rng.choice(_COMP_A) + rng.choice(_COMP_B)
    syl = [rng.choice(_ONSETS) + rng.choice(_VOWELS) for _ in range(rng.choice([2, 2, 3, 3, 4]))]
    return ("".join(syl) + rng.choice(_CODAS)).capitalize()


_PLACE_PREFIX = ["Port", "Mount", "New", "Lake", "Fort", "Old", "Upper", "Lower", "Saint", "Great"]
_PLACE_SUFFIX = ["North", "South", "East", "West", "Central", "Town", "Market", "Junction", "Heights", "Estate", "Village", "Township"]
_VERB_TASKS = ["lock up the shop", "walk the dog", "pick up the kids", "water the plants", "book a taxi", "charge my phone",
               "cook dinner", "wash the car", "buy bread", "call the plumber", "clean the house", "send the invoice",
               "pay the water bill", "visit my aunt", "order the stock", "take out the trash", "collect the laundry",
               "drop off the keys", "meet the landlord", "feed the goats", "service the motorbike", "return the library book",
               "pick up the medicine", "bring my laptop", "check the oven", "sweep the yard", "update the price list",
               "confirm the delivery", "text my brother", "register the baby"]
_NOUN_TASKS = ["the football practice", "my dentist appointment", "the church choir rehearsal", "the village committee",
               "my driving lesson", "the market day", "the community clean up", "my savings group contribution"]
_ADVERBS = ["early", "again", "on time"]


def make_task_pool(pool: list[dict], guard_examples: list[dict] = (), extra_tasks=()) -> dict:
    """Task phrases for swapping: every task seen in the training pool + generated ones. `guard_examples` (dev + val):
    generated phrases that already occur in those requests are dropped so they cannot inflate your scores."""
    guard = normalise(" ".join(e["request"] for e in guard_examples))
    verb, noun = set(), set()
    for ex in pool:
        for c in calls_of(ex["answer"]):
            t = c["parameters"].get("task")
            if isinstance(t, str) and not any(ch.isdigit() for ch in t):
                (noun if t.split()[0].lower() in ("the", "my", "a", "our", "your", "their") else verb).add(t)
    for t in extra_tasks:  # tasks found in pseudo-labelled dev/test requests (same guard against the validation set)
        if isinstance(t, str) and t.strip() and not any(ch.isdigit() for ch in t) and normalise(t) not in guard:
            (noun if t.split()[0].lower() in ("the", "my", "a", "our", "your", "their") else verb).add(t)
    for t in _VERB_TASKS:
        if normalise(t) not in guard:
            verb.add(t)
    for t in _NOUN_TASKS:
        if normalise(t) not in guard:
            noun.add(t)
    verb |= {f"{t} {adv}" for t in _VERB_TASKS for adv in _ADVERBS if normalise(f"{t} {adv}") not in guard and len(verb) < 10_000}
    return {"verb": sorted(verb), "noun": sorted(noun)}


def swap_tasks(ex: dict, task_pool: dict, rng: random.Random):
    """Replace the reminder task (verb-phrase with verb-phrase, noun-phrase with noun-phrase) in request AND label."""
    new = copy.deepcopy(ex)
    calls = calls_of(new["answer"])
    req, changed = new["request"], False
    for c in calls:
        t = c["parameters"].get("task")
        if not isinstance(t, str) or any(ch.isdigit() for ch in t):
            continue
        kind = "noun" if t.split()[0].lower() in ("the", "my", "a", "our", "your", "their") else "verb"
        pat = re.compile(r"(?<!\w)" + re.escape(t) + r"(?!\w)", re.I)
        if not pat.search(req):
            continue
        repl = rng.choice([x for x in task_pool[kind] if x.lower() != t.lower()])
        req = pat.sub(lambda m: _match_case(m.group(0), repl), req, count=1)
        c["parameters"]["task"] = repl
        changed = True
    if not changed:
        return None
    new["request"], new["answer"], new["id"] = req, (calls if len(calls) > 1 else calls[0]), ex["id"] + "-task"
    return new


def build_augmentation_v2(pool, tools, lexicon, task_pool, seed=0, per_example=2, synthetic_p=0.4, task_p=0.6, synonym_p=0.0, two_word_p=0.0, multi_word_p=0.0, syn_split="train"):
    rng, out, rejected = random.Random(seed), [], 0
    for ex in pool:
        for k in range(per_example):
            base = ex
            n = swap_entities(base, lexicon, rng, synthetic_p=synthetic_p, two_word_p=two_word_p, multi_word_p=multi_word_p)
            if n is None:
                n = base if rng.random() < task_p else None  # task-only variant when there is no entity to swap
            if n is None:
                continue
            if rng.random() < task_p:
                t = swap_tasks(n, task_pool, rng)
                n = t if t is not None else (n if n is not base else None)
            if rng.random() < synonym_p:
                src = n if n is not None else base
                sv = synonym_variant(src, rng, split=syn_split)
                if sv is not None:
                    n = sv
            if n is None or n is base:
                continue
            if verify(n["request"], n["answer"], tools, n["tools"])[0]:
                rejected += 1
                continue
            n = dict(n, id=f"{ex['id']}-v2-{k}")
            out.append(n)
    print(f"augmentation v2: {len(out):,} kept, {rejected} rejected by verifier")
    return out


# ----------------------------------------------------------------------------
# 10. REPAIR v2 - more deterministic fixes. Safety rule for EVERY fix: it may only fire on values that are certainly
#     wrong, and it must modify 0 of the 15,000 gold answers (tested in Notebook 01).
# ----------------------------------------------------------------------------
import math

_AM = re.compile(r"(?<![a-z])(am|a\.m\.?)(?![a-z])|morning", re.I)
_PM = re.compile(r"(?<![a-z])(pm|p\.m\.?)(?![a-z])|afternoon|evening", re.I)


def fit_common_words(examples: list[dict], min_df: float = 0.005) -> frozenset:
    """Words that are common in requests AFTER removing the gold entities (names, places, providers...). So 'Lagos' is not
    counted as common, but 'please', 'going', "i'm" are. Used to spot values such as "I'm going" that cannot be an entity."""
    df = Counter()
    for ex in examples:
        text = normalise(ex["request"])
        for c in calls_of(ex["answer"]):
            for f in ("recipient", "location", "crop", "provider", "network"):
                v = c["parameters"].get(f)
                if isinstance(v, str):
                    text = text.replace(normalise(v), " ")
        df.update(set(text.split()))
    return frozenset(w for w, n in df.items() if n / len(examples) >= min_df)


def _amount_candidates(request: str) -> list[float]:
    longnums = {float(m.group(0)) for m in re.finditer(r"\d{7,}", re.sub(r"[\s\-]", "", request))}
    return sorted(c for c in number_candidates(request) if c > 0 and c not in longnums and c < 1e9)


def _is_bad_entity_word(w: str, common: frozenset) -> bool:
    n = normalise(w)
    return n.upper() in ISO or (w[:1].islower() and n in common) or n in {"im", "ive", "ill"}


def repair_answer_v2(request: str, answer, stop=frozenset(), common=frozenset(), stats: Counter | None = None):
    """span snapping + amount + entity-trim + AM/PM + shared-value fallback. Returns (answer, n_fixed)."""
    ans, n = repair_answer(request, answer, stop=stop)  # (1) copy fields not in the request -> nearest span
    if stats is not None and n:
        stats["snap"] += n
    if ans is None:
        return ans, n
    try:
        calls = copy.deepcopy(calls_of(ans))
        cands = _amount_candidates(request)
        for c in calls:
            p = c.get("parameters")
            if not isinstance(p, dict):
                continue
            # (2) amount not derivable from the request -> nearest amount that IS in the request (log distance)
            a = p.get("amount")
            if isinstance(a, (int, float)) and not isinstance(a, bool) and a > 0 and float(a) not in number_candidates(request) and cands:
                p["amount"] = min(cands, key=lambda x: abs(math.log(x / a)))
                p["amount"] = int(p["amount"]) if float(p["amount"]).is_integer() else p["amount"]
                n += 1
                if stats is not None:
                    stats["amount"] += 1
            # (3) entity values: strip currency codes / common words at the edges ("Alhassan Issah GHS" -> "Alhassan Issah")
            for f in ("recipient", "location"):
                v = p.get(f)
                if isinstance(v, str) and v.strip() and normalise(v) in normalise(request):
                    words = v.split()
                    while words and _is_bad_entity_word(words[-1], common) and len(words) > 1:
                        words.pop()
                    while words and _is_bad_entity_word(words[0], common) and len(words) > 1:
                        words.pop(0)
                    if words and all(_is_bad_entity_word(w, common) for w in words):  # nothing name-like left -> reuse the other call's value
                        other = [x["parameters"].get(f) for x in calls if x is not c and isinstance(x.get("parameters"), dict)
                                 and isinstance(x["parameters"].get(f), str) and not all(_is_bad_entity_word(w, common) for w in x["parameters"][f].split())]
                        if other:
                            words = other[0].split()
                        else:  # no other call to copy from: first non-common word after the usual preposition ("... at mongu thx")
                            prep = r"(?:in|at|around|near|within|from)" if f == "location" else r"(?:to|for)"
                            for m in re.finditer(rf"(?<![A-Za-z]){prep}\s+([^\s,.;:!?()]+)", request, re.I):
                                w = m.group(1)
                                if w.isalpha() and not _is_bad_entity_word(w, common) and normalise(w) not in stop:
                                    words = [w]
                                    break
                    new = " ".join(words)
                    if new and normalise(new) != normalise(v) and normalise(new) in normalise(request):
                        p[f] = new
                        n += 1
                        if stats is not None:
                            stats["entity_trim"] += 1
            # (4) AM/PM contradiction, using ONLY the cue attached to this exact time ("6 in the morning", "7pm"):
            t = p.get("time")
            if isinstance(t, str) and _TIME_RE.match(t):
                hh, mm = int(t[:2]), t[3:]
                h12 = hh % 12 or 12
                m = re.search(rf"(?<![\d:.])0?{h12}(?:[:.]{mm})?\s*(?:(a\.?m\b)|(p\.?m\b)|in the (morning)|in the (?:afternoon|evening))", request, re.I)
                if m:
                    is_am = bool(m.group(1) or m.group(3))
                    if is_am and 13 <= hh <= 23:
                        p["time"] = f"{hh - 12:02d}:{mm}"; n += 1
                        if stats is not None:
                            stats["ampm"] += 1
                    elif not is_am and 1 <= hh <= 11:
                        p["time"] = f"{hh + 12:02d}:{mm}"; n += 1
                        if stats is not None:
                            stats["ampm"] += 1
        return (calls if isinstance(ans, list) else calls[0]), n
    except (TypeError, KeyError, AttributeError, ValueError, ZeroDivisionError):
        return ans, n


def repair_predictions_v2(preds: dict, examples: list[dict], stop=frozenset(), common=frozenset(), verbose=True):
    out, stats = {}, Counter()
    for ex in examples:
        out[ex["id"]], _ = repair_answer_v2(ex["request"], preds.get(ex["id"]), stop, common, stats)
    if verbose:
        print("repairs applied:", dict(stats) or "none")
    return out


# ----------------------------------------------------------------------------
# 11. REPAIR v3 - fixes found from the dev diagnosis (invented tool names, hallucinated phone numbers, task boundaries,
#     providers outside the closed list, ISO case). Same safety rule: 0 gold answers may be modified.
# ----------------------------------------------------------------------------
# Kinship words / honorifics that are NOT part of a recipient's name ("Aunty Kwilasa" -> "Kwilasa"). Written from general knowledge and
# validated against the 15,000 gold recipients in Notebook 01: none of them starts with one of these words.
TITLES = frozenset("aunty auntie aunt uncle mama mum mummy mom mother dad daddy papa baba father sister brother bro sis cousin "
                   "mr mrs ms miss dr prof pastor madam sir oga boss bhai nephew niece friend colleague neighbour neighbor".split())
_WEEKDAY_SET = set(WEEKDAYS)
_TRAIL_PREP = {"on", "at", "by", "this", "next", "every", "until", "before"}  # NOT "in"/"for": "bring the goats in" is a valid task


def fit_closed_sets(examples: list[dict]) -> dict:
    """Surface forms the dataset uses for the closed-list fields (providers, networks)."""
    out = {"provider": set(), "network": set()}
    for ex in examples:
        for c in calls_of(ex["answer"]):
            for f in out:
                v = c["parameters"].get(f)
                if isinstance(v, str):
                    out[f].add(normalise(v))
    return out


def _digit_candidates(request: str) -> list[str]:
    cands = []
    for m in re.finditer(r"\+?\d[\d\s\-()]{4,}\d", request):
        c = re.sub(r"[\s\-()]", "", m.group(0))
        if len(re.sub(r"\D", "", c)) >= 6:
            cands.append(c)
    return cands


def repair_answer_v3(request: str, answer, tools: dict, offered: list[str], stop=frozenset(), common=frozenset(),
                     closed: dict | None = None, stats: Counter | None = None):
    """repair v2 + tool-name snap, schema-key cleanup, ISO case, phone/meter snap, task trim, closed-list providers."""
    ans, n = repair_answer_v2(request, answer, stop, common, stats)
    if ans is None:
        return ans, n

    def bump(key):
        nonlocal n
        n += 1
        if stats is not None:
            stats[key] += 1

    try:
        calls = copy.deepcopy(calls_of(ans))
        rq_norm, rq_digits = normalise(request), re.sub(r"[\s\-()]", "", request)
        for c in calls:
            p = c.get("parameters")
            if not isinstance(c, dict) or not isinstance(p, dict):
                continue
            # (a) invented tool name ("push", "send_reminder") -> the offered tool whose parameter names match best
            if c.get("tool") not in offered:
                keys = set(p)
                score = lambda t: len(keys & set(tools[t]["parameters"])) / max(1, len(keys | set(tools[t]["parameters"])))
                best = max(offered, key=score)
                if score(best) >= 0.5:
                    c["tool"] = best
                    bump("tool_snap")
            tool = c.get("tool")
            if tool in tools:
                schema = tools[tool]["parameters"]
                for k in [k for k in p if k not in schema and p[k] is not None]:  # invented parameter names carrying a value
                    del p[k]
                    bump("extra_key")
                for k in schema:
                    p.setdefault(k, None)
            # (b) ISO codes are upper-case
            for f in ("currency", "from_currency", "to_currency"):
                v = p.get(f)
                if isinstance(v, str) and v != v.upper() and v.upper() in ISO:
                    p[f] = v.upper()
                    bump("iso_case")
            # (c) phone / meter not in the request -> the most similar digit string that IS in the request
            for f in ("phone", "meter_number"):
                v = p.get(f)
                if isinstance(v, str) and v and v not in rq_digits:
                    used = {x["parameters"].get(f) for x in calls if x is not c and isinstance(x.get("parameters"), dict)}
                    cands = [d for d in _digit_candidates(request) if d not in used]
                    if cands:
                        p[f] = max(cands, key=lambda d: SequenceMatcher(None, re.sub(r"\D", "", v), re.sub(r"\D", "", d)).ratio())
                        bump("digits_snap")
            # (d) reminder task must not carry the date/time words ("take my drugs on Monday" -> "take my drugs")
            t = p.get("task")
            if tool == "set_reminder" and isinstance(t, str) and normalise(t) in rq_norm:
                words = t.split()
                while len(words) > 1 and normalise(words[-1]) in _TRAIL_PREP:
                    words.pop()
                if len(words) > 2 and normalise(words[-1]) in (_WEEKDAY_SET | {"today", "tomorrow", "tonight"}) \
                        and normalise(words[-2]) in _TRAIL_PREP | {"this", "next"}:
                    words = words[:-2]
                    while len(words) > 1 and normalise(words[-1]) in _TRAIL_PREP:
                        words.pop()
                new = " ".join(words)
                if new and normalise(new) != normalise(t):
                    p["task"] = new
                    bump("task_trim")
            # (b2) "this sat" is Saturday, not today: weekday abbreviation attached to a preposition, and no today/tomorrow cue anywhere
            if tool in tools and "date" in tools[tool]["parameters"] and p.get("date") in ("today", "tomorrow") \
                    and not re.search(r"\b(today|tomorrow|tonight|tmrw|tmr|2moro|now)\b", request, re.I):
                m = re.search(r"\b(?:on|this|next|by|every|until|coming|for)\s+(mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun)\b", request, re.I)
                if m:
                    full = {"mon": "monday", "tue": "tuesday", "tues": "tuesday", "wed": "wednesday", "thu": "thursday", "thur": "thursday",
                            "thurs": "thursday", "fri": "friday", "sat": "saturday", "sun": "sunday"}[m.group(1).lower()]
                    p["date"] = full
                    bump("weekday_abbrev")
            # (b3) a currency that has NO written cue in the request is certainly wrong (0 of 15,000 gold answers): if exactly one
            #      other currency is written there, use it ("N1,500" is naira, not rand)
            cur_fields = [f for f in ("currency", "from_currency", "to_currency") if isinstance(p.get(f), str)]
            for f in cur_fields:
                v = p[f]
                if v in ISO and not re.search(CURRENCY_CUES[v], request, re.I):
                    others = {p[g] for g in cur_fields if g != f}
                    cands = [cc for cc in ISO if cc not in others and re.search(CURRENCY_CUES[cc], request, re.I)]
                    if len(cands) == 1:
                        p[f] = cands[0]
                        bump("currency_cue")
            # (b4) a currency value that is not an ISO code ("R2K") -> the one currency that IS written in the request
            for f in ("currency", "from_currency", "to_currency"):
                v = p.get(f)
                if isinstance(v, str) and v.upper() not in ISO:
                    others = {p[g] for g in ("currency", "from_currency", "to_currency") if g != f and isinstance(p.get(g), str)}
                    cands = [cc for cc in ISO if cc not in others and re.search(CURRENCY_CUES[cc], request, re.I)]
                    if len(cands) == 1:
                        p[f] = cands[0]
                        bump("currency_not_iso")
            # (b5) kinship words / honorifics are not part of the recipient name
            v = p.get("recipient")
            if isinstance(v, str) and len(v.split()) >= 2:
                words = v.split()
                while len(words) >= 2 and normalise(words[0]) in TITLES:
                    words.pop(0)
                if len(words) != len(v.split()):
                    p["recipient"] = " ".join(words)
                    bump("title_strip")
            # (b6) provider / network left empty although the request names exactly one (e.g. a spelling the model had not seen)
            if closed:
                for f in ("provider", "network"):
                    if f in p and p[f] is None:
                        ms = [sp for sp in _spans(request, 3) if normalise(sp) in closed[f]]
                        maximal = {normalise(sp) for sp in ms if not any(normalise(sp) != normalise(t) and normalise(sp) in normalise(t) for t in ms)}
                        if len(maximal) == 1:
                            p[f] = max(ms, key=len)
                            bump("fill_provider")
            # (e) providers / networks come from a closed list
            if closed:
                for f in ("provider", "network"):
                    v = p.get(f)
                    if isinstance(v, str) and normalise(v) not in closed[f]:
                        spans = sorted((s for s in _spans(request, 3) if normalise(s) in closed[f]), key=lambda s: -len(s))
                        if spans:
                            p[f] = spans[0]
                            bump("closed_list")
        return (calls if isinstance(ans, list) else calls[0]), n
    except (TypeError, KeyError, AttributeError, ValueError):
        return ans, n


def repair_predictions_v3(preds: dict, examples: list[dict], tools: dict, stop=frozenset(), common=frozenset(), closed=None, verbose=True):
    out, stats = {}, Counter()
    for ex in examples:
        out[ex["id"]], _ = repair_answer_v3(ex["request"], preds.get(ex["id"]), tools, ex["tools"], stop, common, closed, stats)
    if verbose:
        print("repairs applied:", dict(stats) or "none")
    return out


# ----------------------------------------------------------------------------
# 12. TEMPLATE-SHIFT TOOLS: verb synonyms (training) + HELD-OUT synonyms (honest measurement of new phrasing)
#     Lists are written from general knowledge. During development, training only sees even-indexed alternatives; the odd-indexed
#     ones are used ONLY to build `val_shift`, so a good val_shift score means the model generalises to verbs it never saw.
#     For the final model use split="any" (all alternatives).
# ----------------------------------------------------------------------------
SYNONYMS = [
    (r"\bsend\b", ["transfer", "push", "wire", "remit", "dispatch", "forward"]),
    (r"\btransfer\b", ["send", "push", "wire", "remit", "move", "forward"]),
    (r"\bbuy\b", ["purchase", "get", "grab", "order", "fetch", "secure"]),
    (r"\btop up\b", ["recharge", "refill", "load", "credit", "reload", "fill up"]),
    (r"\bremind me\b", ["nudge me", "ping me", "alert me", "notify me", "prompt me", "buzz me"]),
    (r"\bset a reminder\b", ["schedule a reminder", "create a reminder", "add a reminder", "make a reminder", "log a reminder", "put a reminder"]),
    (r"\breport\b", ["flag", "log", "raise", "file", "submit", "lodge"]),
    (r"\bcheck\b", ["see", "look up", "show", "verify", "pull up", "find"]),
    (r"\bconvert\b", ["change", "work out", "calculate", "exchange", "swap", "figure out"]),
]


def synonym_variant(ex: dict, rng: random.Random, split: str = "train", max_subs: int = 2):
    """Replace 1-2 trigger verbs by synonyms. split: 'train' (even-indexed alternatives), 'heldout' (odd-indexed), 'any' (all)."""
    req, subs = ex["request"], 0
    order = list(SYNONYMS)
    rng.shuffle(order)
    for pat, alts in order:
        if subs >= max_subs:
            break
        pool = alts[0::2] if split == "train" else alts[1::2] if split == "heldout" else alts
        m = re.search(pat, req, re.I)
        if not m:
            continue
        repl = rng.choice(pool)
        if m.group(0)[0].isupper():
            repl = repl[0].upper() + repl[1:]
        req = req[:m.start()] + repl + req[m.end():]
        subs += 1
    if subs == 0:
        return None
    new = dict(ex, request=req, id=ex["id"] + "-syn")
    return new


def make_shift_validation(val: list[dict], tools: dict, seed: int = 0) -> list[dict]:
    """val examples rewritten with HELD-OUT verb synonyms (labels unchanged). Measures robustness to unseen phrasing."""
    rng, out = random.Random(seed), []
    for ex in val:
        n = synonym_variant(ex, rng, split="heldout", max_subs=2)
        if n is not None and not verify(n["request"], n["answer"], tools, n["tools"])[0]:
            out.append(n)
    return out


# ----------------------------------------------------------------------------
# 13. CANDIDATE SELECTION (CPU-safe; used by Notebooks 03 and 04)
# ----------------------------------------------------------------------------
def greedy(cands: dict) -> dict:
    return {k: v[0] for k, v in cands.items()}


def vote(cands: dict, examples, tools) -> dict:
    """Pick, per request, the candidate that (1) passes the hard verifier checks and (2) is most frequent;
    ties go to the earliest candidate (greedy comes first). Falls back to greedy if nothing passes."""
    out = {}
    for ex in examples:
        cs = cands[ex["id"]]
        good = [c for c in cs if c is not None and not verify(ex["request"], c, tools, ex["tools"])[0]]
        pool = good or [c for c in cs if c is not None] or [None]
        counts = Counter(canonical(c) for c in pool)
        best = max(pool, key=lambda c: (counts[canonical(c)], -pool.index(c)))
        out[ex["id"]] = best
    return out


def diff_fields(a, b) -> list[str]:
    """How two answers differ: ['n_calls'], ['tool@2'], or the (tool.parameter) names whose values differ."""
    try:
        ca, cb = calls_of(a), calls_of(b)
    except Exception:  # noqa: BLE001
        return ["unreadable"]
    if len(ca) != len(cb):
        return ["n_calls"]
    out = []
    for i, (x, y) in enumerate(zip(ca, cb)):
        if x.get("tool") != y.get("tool"):
            out.append(f"tool@{i + 1}")
            continue
        for k in set(x["parameters"]) | set(y["parameters"]):
            if canonical({"tool": "t", "parameters": {k: x["parameters"].get(k)}}) != canonical({"tool": "t", "parameters": {k: y["parameters"].get(k)}}):
                out.append(f"{x['tool']}.{k}")
    return out


# ----------------------------------------------------------------------------
# 14. TRAINING-PLAN HELPERS (pure python, unit-tested; used by hack_train.fine_tune)
# ----------------------------------------------------------------------------
def plan_updates(batches_per_epoch: list[int], accum: int):
    """Gradient accumulation plan. An optimizer step happens every `accum` micro-batches, and ALWAYS at the end of an epoch (so a
    window never straddles two epochs). Returns (boundaries, window_len): boundaries = 1-based micro-step counts after which the
    optimizer steps; window_len[s] = size of the accumulation window that micro-step s belongs to (used to scale its loss)."""
    boundaries, window_len, offset = [], [], 0
    for m in batches_per_epoch:
        j = 0
        while j < m:
            w = min(accum, m - j)
            boundaries.append(offset + j + w)
            window_len += [w] * w
            j += w
        offset += m
    return boundaries, window_len


def choose_lora_targets(module_names: list[str]):
    """LoRA on the language model only. The multimodal Gemma 3 4B also contains a vision tower whose q_proj/k_proj/v_proj would
    match a naive 'all-linear'; that wastes memory and time. For text-only models (270M, 1B) 'all-linear' is right."""
    if any("language_model" in n for n in module_names):
        return r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    return "all-linear"


def should_early_stop(logged_losses: list[float], micro_step: int, min_micro: int = 2500, threshold: float = 0.0002, consecutive: int = 2) -> bool:
    """Early-stopping rule on the logged training loss (each logged value = mean over the last `log_every` micro-batches,
    rounded to 4 decimals). Never fires before `min_micro` micro-steps. Fires when the last `consecutive` logged losses are ALL
    <= threshold, i.e. (0.0001, 0.0001), (0.0002, 0.0002), (0.0002, 0.0001) or (0.0001, 0.0002) with the defaults."""
    if micro_step < min_micro or len(logged_losses) < consecutive:
        return False
    return all(x <= threshold + 1e-12 for x in logged_losses[-consecutive:])


# ----------------------------------------------------------------------------
# 15. TEST-DAY HELPERS (CPU-safe, unit-tested)
# ----------------------------------------------------------------------------
def validate_examples(examples: list[dict], tools: dict, name: str = "test", expected_n: int | None = None) -> list[str]:
    """Sanity-check a released file BEFORE spending GPU time on it. Returns a list of problems (empty = fine) and prints a summary."""
    problems, ids = [], set()
    for i, e in enumerate(examples):
        for k in ("id", "request", "tools"):
            if k not in e:
                problems.append(f"{name}[{i}] is missing '{k}'")
        if e.get("id") in ids:
            problems.append(f"duplicate id {e.get('id')}")
        ids.add(e.get("id"))
        unknown = [t for t in e.get("tools", []) if t not in tools]
        if unknown:
            problems.append(f"{e.get('id')}: tools not in tools.json: {unknown}")
        if len(problems) > 20:
            problems.append("... (stopping after 20 problems)")
            break
    n_tools = Counter(len(e.get("tools", [])) for e in examples)
    print(f"{name}: {len(examples):,} examples · first id {examples[0].get('id') if examples else None} · tools per request {dict(sorted(n_tools.items()))}")
    if expected_n and len(examples) != expected_n:
        problems.append(f"expected {expected_n:,} examples but found {len(examples):,}")
    print("  OK" if not problems else "  PROBLEMS:\n   - " + "\n   - ".join(problems))
    return problems


def predict_resumable(predict_fn, examples: list[dict], out_path: str, chunk: int = 400, log=print) -> dict:
    """Run `predict_fn(list_of_examples) -> {id: [answers]}` in chunks, saving progress to `out_path` after EVERY chunk. If the
    session dies, run it again: finished ids are skipped. Returns {id: [answers]} for all examples."""
    import os
    import time
    done = json.load(open(out_path)) if os.path.exists(out_path) else {}
    todo = [e for e in examples if e["id"] not in done]
    log(f"{len(done):,} already done, {len(todo):,} to do")
    t0, n0 = time.time(), len(done)
    for i in range(0, len(todo), chunk):
        part = todo[i:i + chunk]
        done.update(predict_fn(part))
        tmp = out_path + ".tmp"
        json.dump(done, open(tmp, "w"))
        os.replace(tmp, out_path)  # atomic: a crash can never leave a half-written file
        rate = (time.time() - t0) / (len(done) - n0)
        log(f"{len(done):,}/{len(examples):,} done · {rate:.2f} s/request · ≈ {(len(todo) - i - len(part)) * rate / 60:.0f} min left")
    return {e["id"]: done[e["id"]] for e in examples}


# ----------------------------------------------------------------------------
# 16. TARGETED RE-SAMPLING (CPU-safe selection logic; the sampling itself runs in Notebook 06)
# ----------------------------------------------------------------------------
def select_suspects(examples: list[dict], raw: dict, fixed: dict, tools: dict, other_candidates: dict | None = None,
                    max_frac: float = 0.15) -> dict:
    """Pick the requests whose answer is most likely wrong, using ONLY label-free signals. Returns {id: [reasons]} ordered by priority
    and capped at max_frac of the examples.
      hard      the repaired answer still breaks a README rule
      repaired  a repair had to change the model's raw answer (the raw answer was certainly wrong)
      disagree  another model's candidate differs from the repaired answer
      soft      the repaired answer carries a soft flag
    """
    scored = []
    for e in examples:
        i = e["id"]
        reasons = []
        a = fixed.get(i)
        hard, soft = verify(e["request"], a, tools, e["tools"]) if a is not None else (["unreadable"], [])
        if hard:
            reasons.append("hard")
        if canonical(raw.get(i)) != canonical(a):
            reasons.append("repaired")
        if other_candidates and any(canonical(c) != canonical(a) for c in other_candidates.get(i, []) if c is not None):
            reasons.append("disagree")
        if soft:
            reasons.append("soft")
        if reasons:
            scored.append((min({"hard": 0, "repaired": 1, "disagree": 2, "soft": 3}[r] for r in reasons), i, reasons))
    scored.sort(key=lambda x: (x[0], x[1]))
    return {i: r for _, i, r in scored[: int(max_frac * len(examples))]}


# ----------------------------------------------------------------------------
# 17. SELF-TRAINING (organisers allow augmented data and pseudo-labels for unlabeled dev/test)
# ----------------------------------------------------------------------------
def build_pseudo_labels(examples: list[dict], raw: dict, tools: dict, stop=frozenset(), common=frozenset(), closed=None,
                        other_runs: list | None = None, tag: str = "pseudo"):
    """Keep only HIGH-CONFIDENCE model answers as pseudo-labels. An answer is kept when it
       - was parsed,                                   - needed NO repair (the raw answer was already valid),
       - breaks no hard rule and carries no soft flag, - and, if other models are given, ALL of them agree with it.
    Returns (pseudo_examples, reason_counts). Training on these cannot fix a confidently wrong answer; it teaches the model the new
    templates/entities in context, which is what helps the doubtful requests."""
    fixed = repair_predictions_v3(raw, examples, tools, stop, common, closed, verbose=False)
    keep, why = [], Counter()
    for e in examples:
        a_raw, a_fix = raw.get(e["id"]), fixed.get(e["id"])
        if a_raw is None:
            why["unreadable"] += 1; continue
        if canonical(a_raw) != canonical(a_fix):
            why["needed_repair"] += 1; continue
        hard, soft = verify(e["request"], a_fix, tools, e["tools"])
        if hard:
            why["hard_flag"] += 1; continue
        if soft:
            why["soft_flag"] += 1; continue
        if other_runs and any(canonical(o.get(e["id"])) != canonical(a_fix) for o in other_runs):
            why["models_disagree"] += 1; continue
        why["kept"] += 1
        keep.append({"id": f"{tag}-{e['id']}", "request": e["request"], "tools": e["tools"], "answer": a_fix,
                     "meta": {"category": "pseudo", "kind": tag, "country": "NA", "style": "NA"}})
    return keep, why


def lexicon_from_pseudo(pseudo: list[dict], countries=("NG", "GH", "KE", "UG", "TZ", "RW", "ZA", "ZM", "ET")):
    """Entity lexicon (names, places, crops) and task phrases taken from verified pseudo-labels, in the format swap_entities expects."""
    names, places, crops, tasks = set(), set(), set(), set()
    for ex in pseudo:
        for c in calls_of(ex["answer"]):
            p = c["parameters"]
            r = p.get("recipient")
            if isinstance(r, str) and not re.fullmatch(r"\+?\d+", r):
                names.update(w for w in r.split() if w.isalpha() and len(w) >= 3 and normalise(w) not in TITLES)
            for key, bag in (("location", places), ("crop", crops), ("task", tasks)):
                v = p.get(key)
                if isinstance(v, str) and v.strip():
                    bag.add(v.strip())
    names, places = sorted(names), sorted(places)
    lex = {"names": {c: names for c in countries}, "places": {c: places for c in countries}, "crops": sorted(crops)}
    return lex, sorted(tasks)
