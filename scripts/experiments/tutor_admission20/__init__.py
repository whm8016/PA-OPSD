"""E2. Identical, training-only public cards and a frozen SFT model."""

from pathlib import Path
from ..dk_teacher128 import BASE, O, MATCH, R as DK, rows, read, lines, dump, sha
from ..tutor_evolve20 import R as E, SRC as E_SRC, BUNDLE, ANCHOR, PIN, PINS as FROZEN
from ..tutor_feedback20.core import digest

__all__ = [
    "BASE",
    "O",
    "MATCH",
    "DK",
    "rows",
    "read",
    "lines",
    "dump",
    "sha",
    "E",
    "E_SRC",
    "BUNDLE",
    "ANCHOR",
    "PIN",
    "digest",
]
SRC = Path(__file__).parent
R = O / "tutor_admission20_20261220_r1"
SFT = MATCH / "sft420.jsonl"
GROUND = O / "grounded_opd_bupt_20261215_r1/panel01/train.jsonl"
RAW = O / "gold_evidence_first/inputs_v1/sft_memory_first.jsonl"
ITEMS = O / "structure420_20261219_r1/release/teacher_only/items.jsonl"
INDEX = ITEMS.parent / "train420.jsonl"
SOURCE = E / "probe_smoke01/evidence.jsonl"
SOURCE_IDS = E / "offline01/manifest.jsonl"
SAMPLED = GROUND.parents[1] / "uniform/rollouts.jsonl"
SFTMODEL = MATCH.parents[1] / "sft420/adapter/adapter_model.safetensors"
TARGET_IDS = "08a8f76fcaf1884c4c7e77ded166ce025d1106a40c8332d75add65a8a34a316c"
TARGET_PUBLIC = "f3ca253506db3f17f127bd20cfbca821ec31c1ed483dba63573247b0417ddfe0"
PINS = {
    SFT: "8e4abd5ffa92d43ebf096c43294dc808ecb62a452824e94dce02a2557800dbca",
    GROUND: "4ec7b738020f786867dfa92bb9bc012454ff8ce0f18560b8af895afdf7aa1009",
    RAW: "dd01134a0c0b3065e37dec64027de975c0e77e71c63e5721ac70004fff346fbf",
    ITEMS: "93b70fb1191f0f816ab62a14073bf9cfac25525f7535dfc8017bb82a25ffd65a",
    INDEX: "89e5e62a61b71b0be519e58dd20bc2986626a2716e82f3b9ba2640ab49ebf430",
    SOURCE: "6108b8c70231a6980d85bd7cc00fe18d1435350b75fba5fa647242466c913145",
    SOURCE_IDS: "3aa215c8bb8c4b5b69df3e18bb2a9c21cf2d75d527d61a666dd672bddf21ab68",
    SFTMODEL: BASE,
    **{
        p: FROZEN[p]
        for p in (
            BUNDLE / "fit.jsonl",
            BUNDLE / "code.zip",
            ANCHOR,
            PIN,
            DK / "draft01/result/draft.jsonl",
        )
    },
    E_SRC
    / "lesson.py": "1ccce4134be3126f06de7b49e8c34538230ec49f8718a4fdb69a83d240c733a1",
    E_SRC
    / "screen.py": "5f18a8bfd2ce26f82efeca711690362fa648e5724bb41225d508bc99730d43b4",
    SRC.parent
    / "tutor_feedback20/core.py": "5b9f087d069ca8b75b6f8b18690e01b1e03610927b305479d33ad84b9368da62",
}
SAMPLING_SHA = "d9464115bfdaf69a6465572683a9e4b6ddc8cb021de3328491485868f388ae49"
