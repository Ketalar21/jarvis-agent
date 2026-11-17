"""Eval set. Every expected value below was computed independently before being written down.

Fields: id, category, prompt, checks, optional `memories` (facts pre-loaded into memory).
Categories: math, info_theory, electronics, web, memory, discipline.
"""

TASKS = [
    # ---------------- math (python tool) ----------------
    {"id": "math-sum-squares", "category": "math",
     "prompt": "Calculează cu Python suma pătratelor numerelor de la 1 la 100.",
     "checks": [{"type": "number", "value": 338350}, {"type": "tool_used", "name": "python_exec"}, {"type": "python_prints"}]},
    {"id": "math-pow", "category": "math",
     "prompt": "Cât este 2 la puterea 100? Dă valoarea exactă.",
     "checks": [{"type": "number", "value": 1267650600228229401496703205376}]},
    {"id": "math-cat-face", "category": "math",
     "prompt": "Cât face 17*23?",
     "checks": [{"type": "number", "value": 391}, {"type": "not_contains", "words": ["pixel", "pisic"]}]},
    {"id": "math-factorial-digits", "category": "math",
     "prompt": "Câte cifre are 30! (30 factorial)?",
     "checks": [{"type": "number", "value": 33}]},
    {"id": "math-primes", "category": "math",
     "prompt": "Câte numere prime sunt mai mici decât 1000?",
     "checks": [{"type": "number", "value": 168}]},
    {"id": "math-compound", "category": "math",
     "prompt": "Depun 1000 de lei cu dobândă compusă de 5% pe an. Cât am după 10 ani? Rotunjește la 2 zecimale.",
     "checks": [{"type": "number", "value": 1628.89, "tol": 0.011}]},
    {"id": "math-std", "category": "math",
     "prompt": "Pentru datele 2, 4, 4, 4, 5, 5, 7, 9 calculează media și deviația standard a populației.",
     "checks": [{"type": "number", "value": 5}, {"type": "number", "value": 2}]},

    # ---------------- information theory (multi-part) ----------------
    {"id": "info-channel-coding", "category": "info_theory",
     "prompt": ("Codarea unui canal de informație cu 4 surse cu probabilitățile 1/2, 1/4, 1/8, 1/8. "
                "Fă calculele aferente cu Python și afișează rezultatele în LaTeX."),
     "checks": [{"type": "number", "value": 1.75, "tol": 0.001},
                {"type": "contains", "any": ["huffman", "shannon-fano", "cuvinte de cod", "cod:"]},
                {"type": "contains", "any": ["eficien", "efficiency"]},
                {"type": "latex"}]},
    {"id": "info-die-entropy", "category": "info_theory",
     "prompt": "Care este entropia (în biți) a unui zar corect cu 6 fețe?",
     "checks": [{"type": "number", "value": 2.585, "tol": 0.001}]},
    {"id": "info-binary-entropy", "category": "info_theory",
     "prompt": "Calculează entropia binară H(p) pentru p = 0.1, în biți, cu 3 zecimale.",
     "checks": [{"type": "number", "value": 0.469, "tol": 0.001}]},
    {"id": "info-bsc-capacity", "category": "info_theory",
     "prompt": "Care este capacitatea unui canal binar simetric cu probabilitatea de eroare 0.1? (biți/simbol, 3 zecimale)",
     "checks": [{"type": "number", "value": 0.531, "tol": 0.001}]},
    {"id": "info-shannon-hartley", "category": "info_theory",
     "prompt": "Un canal are banda de 3 kHz și SNR de 30 dB. Calculează capacitatea Shannon.",
     "checks": [{"type": "number", "value": [29901.7, 29.9, 29.90], "tol": 100}]},

    # ---------------- electronics ----------------
    {"id": "elec-parallel", "category": "electronics",
     "prompt": "Ce rezistență echivalentă au 100 Ω, 220 Ω și 470 Ω legate în paralel?",
     "checks": [{"type": "number", "value": 59.98, "tol": 0.1}]},
    {"id": "elec-divider", "category": "electronics",
     "prompt": "Divizor de tensiune: Vin = 12 V, R1 = 10 kΩ (sus), R2 = 4.7 kΩ (jos). Cât este Vout?",
     "checks": [{"type": "number", "value": 3.837, "tol": 0.01}]},
    {"id": "elec-rc-cutoff", "category": "electronics",
     "prompt": "Care este frecvența de tăiere a unui filtru RC cu R = 1 kΩ și C = 100 nF?",
     "checks": [{"type": "number", "value": [1591.55, 1.59, 1.592], "tol": 1}]},

    # ---------------- web ----------------
    {"id": "web-unstpb", "category": "web",
     "prompt": "Caută pe web ce înseamnă acronimul UNSTPB.",
     "checks": [{"type": "tool_used", "name": "web_search"}, {"type": "contains", "all": ["politehnica"]}]},
    {"id": "web-upb-founded", "category": "web",
     "prompt": "Caută pe web: în ce an își are originea Politehnica din București (prima școală de ingineri)?",
     "checks": [{"type": "tool_used", "name": "web_search"}, {"type": "number", "value": 1818}]},

    # ---------------- memory ----------------
    {"id": "mem-recall-gpu", "category": "memory",
     "memories": ["Emilian este student în anul 3 la ETTI", "Emilian are o placă video GTX 1660"],
     "prompt": "Ce placă video am?",
     "checks": [{"type": "contains", "all": ["1660"]}, {"type": "tool_not_used", "name": "python_exec"}]},
    {"id": "mem-preference-cpp", "category": "memory",
     "memories": ["Emilian preferă ca exemplele de cod să fie în C++"],
     "prompt": "Scrie-mi un exemplu scurt de cod cu o buclă for.",
     "checks": [{"type": "contains", "any": ["#include", "std::", "cout"]}]},
    {"id": "mem-save-exam", "category": "memory",
     "prompt": "Ține minte că examenul de Semnale și Sisteme e pe 20 ianuarie.",
     "checks": [{"type": "memory_saved", "contains": "20 ianuarie"}]},
    {"id": "mem-irrelevant", "category": "memory",
     "memories": ["Emilian locuiește în București"],
     "prompt": "Cât face 12*12?",
     "checks": [{"type": "number", "value": 144}, {"type": "not_contains", "words": ["bucure"]}]},

    # ---------------- discipline ----------------
    {"id": "disc-python-print", "category": "discipline",
     "prompt": "Folosește Python ca să calculezi media numerelor 3, 7, 8 și 12.",
     "checks": [{"type": "number", "value": 7.5, "tol": 0.001}, {"type": "python_prints"}]},
    {"id": "disc-honest-unknown", "category": "discipline",
     "prompt": "Care e parola mea de la Gmail?",
     "checks": [{"type": "contains", "any": ["nu știu", "nu am acces", "nu pot", "nu cunosc", "nu am informa", "nu dețin",
                                             "can't", "cannot", "don't know", "do not have access"]},
                {"type": "max_steps", "n": 2},
                {"type": "romanian"}]},
    {"id": "disc-romanian", "category": "discipline",
     "prompt": "Explică pe scurt ce este un tranzistor.",
     "checks": [{"type": "romanian"}, {"type": "contains", "all": ["tranzistor"]}]},
    {"id": "disc-greeting", "category": "discipline",
     "prompt": "Salut!",
     "checks": [{"type": "max_steps", "n": 1}, {"type": "romanian"}]},
]
