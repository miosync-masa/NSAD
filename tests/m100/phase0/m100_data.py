"""M100 ExaData (Zenodo 7541722, time-aggregated anomaly-detection set) — loading and
feature dictionary for Phase 0.

Data layout (gitignored, see .gitignore ``M100/``)::

    M100/anomaly_7541722/0.tar, other.tar           downloaded tarballs (md5 verified)
    M100/anomaly_7541722/rack0/<node>.parquet        extracted rack-0 files
    M100/anomaly_7541722/other/<node>.parquet        extracted other.tar
    M100/exadata_repo/                               official companion repo (gitlab ecs-lab/exadata)

Feature semantics come ONLY from the official IPMI plugin documentation
(``M100/exadata_repo/documentation/plugins/ipmi.md``) and the aggregation code
(``parquet_dataset/node_aggregated_data/step1.py``): every column ``<metric>_{avg,std,min,max}``
is the 15-minute aggregate (np.sum/len, np.std (population), min, max) of the raw 20 s IPMI
samples; ``value`` is the Nagios ``state`` of description ``batchs::client::state`` left-joined
on the 15-min timestamp (step2.py). Nothing is classified by guesswork: a metric whose
documentation says "unspecified" is put in ``Other``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA = REPO_ROOT / 'M100' / 'anomaly_7541722'
DOCREPO = REPO_ROOT / 'M100' / 'exadata_repo'
RESULTS = REPO_ROOT / 'results' / 'm100_phase0'
FIGURES = REPO_ROOT / 'doc' / 'figures' / 'm100_phase0'
AGGS = ('avg', 'std', 'min', 'max')
STEP = pd.Timedelta('15min')

# Nagios encoding for service event handlers (documentation/plugins/nagios.md)
NAGIOS_STATE = {0: 'OK', 1: 'WARNING', 2: 'CRITICAL', 3: 'UNKNOWN'}

# Physical taxonomy, from the documented description of each metric family.
# (pattern, feature_group, subsystem, physical_quantity, rationale)
TAXONOMY = [
    (r'ambient', 'Thermal', 'Node inlet', 'temperature', 'doc: "Temperature at the node inlet"'),
    (r'dimm\d+_temp', 'Thermal', 'Memory', 'temperature', 'doc: "Temperature of DIMM module n. X"'),
    (r'fan\d+_\d+', 'Cooling', 'Node fans', 'rotational speed', 'doc: "Speed of the Fan Y in module X" (RPM)'),
    (r'fan_disk_power', 'Power', 'Cooling (disk fan)', 'power', 'doc: "Power consumption of the disk fan" (W)'),
    (r'gpu\d+_core_temp', 'Thermal', 'GPU', 'temperature', 'doc: "Temperature of the core for the GPU id X"'),
    (r'gpu\d+_mem_temp', 'Thermal', 'GPU', 'temperature', 'doc: "Temperature of the memory for the GPU id X"'),
    (r'gv100card\d+', 'Other', 'unspecified', 'unspecified', 'doc: description "X=0..3", unit "unspecified"'),
    (r'p\d+_core\d+_temp', 'Thermal', 'CPU', 'temperature', 'doc: "Temperature of core n. Y in the CPU socket n. X"'),
    (r'p\d+_io_power', 'Power', 'CPU (I/O subsystem)', 'power', 'doc: "Power consumption for the I/O subsystem for the CPU socket"'),
    (r'p\d+_mem_power', 'Power', 'Memory', 'power', 'doc: "Power consumption for the memory subsystem for the CPU socket"'),
    (r'p\d+_power', 'Power', 'CPU', 'power', 'doc: "Power consumption for the CPU socket n. X"'),
    (r'p\d+_vdd_temp', 'Thermal', 'CPU (voltage regulator)', 'temperature', 'doc: "Temperature of the voltage regulator for the CPU socket"'),
    (r'pcie', 'Thermal', 'PCIe slots', 'temperature', 'doc: "Temperature at the PCIExpress slots"'),
    (r'ps\d+_input_power', 'Power', 'Power supply', 'power', 'doc: "Power consumption at the input of power supply n. X"'),
    (r'ps\d+_input_voltag', 'Power', 'Power supply', 'voltage', 'doc: "Voltage at the input of power supply n. X"'),
    (r'ps\d+_output_curre', 'Power', 'Power supply', 'current', 'doc: "Current at the output of power supply n. X"'),
    (r'ps\d+_output_volta', 'Power', 'Power supply', 'voltage', 'doc: "Voltage at the output of power supply n. X"'),
    (r'total_power', 'Power', 'Node', 'power', 'doc: "Total node power consumption"'),
]


def node_files():
    out = {}
    for sub in ('rack0', 'other'):
        for f in (DATA / sub).glob('*.parquet'):
            out[int(f.stem)] = f
    return dict(sorted(out.items()))


def load_node(node: int) -> pd.DataFrame:
    return pd.read_parquet(node_files()[node])


def base_metric(col: str) -> tuple[str, str]:
    m = re.match(r'^(.*)_(avg|std|min|max)$', col)
    return (m.group(1), m.group(2)) if m else (col, '')


def ipmi_doc() -> pd.DataFrame:
    """Parse the metric table of the official IPMI plugin documentation."""
    rows = []
    txt = (DOCREPO / 'documentation' / 'plugins' / 'ipmi.md').read_text()
    for line in txt.splitlines():
        p = [x.strip() for x in line.strip().strip('|').split('|')]
        if len(p) == 6 and p[0] not in ('Metric', '------') and not p[0].startswith('-'):
            rows.append(dict(doc_metric=p[0], description=p[1], unit_examon=p[2], unit=p[3],
                             raw_value_type=p[4], raw_sampling_period=p[5]))
    d = pd.DataFrame(rows)
    d['regex'] = d.doc_metric.map(lambda s: '^' + re.sub(r'[XY]', r'\\d+', s) + '$')
    return d


def classify(metric: str) -> dict:
    for pat, grp, sub, qty, why in TAXONOMY:
        if re.fullmatch(pat, metric):
            return dict(feature_group=grp, subsystem=sub, physical_quantity=qty, taxonomy_basis=why)
    return dict(feature_group='Other', subsystem='undocumented', physical_quantity='unknown',
                taxonomy_basis='no matching documented metric')


def describe(metric: str, doc: pd.DataFrame) -> dict:
    for _, r in doc.iterrows():
        if re.fullmatch(r.regex, metric):
            return r.drop('regex').to_dict()
    return dict(doc_metric='', description='NOT DOCUMENTED', unit_examon='', unit='',
                raw_value_type='', raw_sampling_period='')
