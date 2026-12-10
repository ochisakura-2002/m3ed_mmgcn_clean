"""V2-R03-BCE Protocol A attribution with the shared R03 batch lifecycle."""

from pathlib import Path

from scripts.analysis.models.multidag_cl.v2_r03_analysis import export, verify
from scripts.analysis.models.multidag_cl.v2_r03_bce_analysis import Bundle
from scripts.runtime.multidag_cl_v2_r03.spec import CONFIG as R03_CONFIG
from scripts.runtime.multidag_cl_v2_r03_bce.history import read_r03, read_v1_training
from scripts.runtime.multidag_cl_v2_r03_bce.qualification import qualification
from scripts.runtime.multidag_cl_v2_r03_bce.runtime import Runtime
from scripts.runtime.multidag_cl_v2_r03_bce.spec import ARM, CONFIG, GROUP, SCHEMA, SYNTHETIC_ROOT, TASK, load_recipe
from scripts.workflows.benchmarks import run_merc_v2_r03 as shared


class Batch(shared.Batch):
    task, arm, schema, group = TASK, ARM, SCHEMA, GROUP
    config, synthetic_root, run_prefix = CONFIG, SYNTHETIC_ROOT, 'v2_r03_bce_s100'
    load_recipe = staticmethod(load_recipe)
    extra_source_files = (Path(__file__).resolve(), R03_CONFIG)
    make_runtime = Runtime
    qualify = staticmethod(qualification)

    @staticmethod
    def add_history_arguments(parser):
        parser.add_argument('--r03-archive', type=Path, help='approved r2_v2_r03_seed100_01.tar.gz')

    @staticmethod
    def history_status(args):
        if args.r03_archive is None:
            raise FileNotFoundError('supply the approved R03 analysis archive with --r03-archive')
        reference = shared.history(args)
        r03 = read_r03(args.r03_archive, reference)
        read_v1_training(args.paired_archive, reference)
        return {'status': 'CERTIFIED', 'v1': reference.receipt, 'r03': r03.receipt}

    def structure_record(self, reference):
        if self.args.r03_archive is None:
            raise FileNotFoundError('supply the approved R03 analysis archive with --r03-archive')
        record = super().structure_record(reference)
        self.r03 = read_r03(self.args.r03_archive, reference, record)
        self.v1_tables = read_v1_training(self.args.paired_archive, reference)
        return {**record, 'r03_comparator': self.r03.receipt}

    @staticmethod
    def verify_archive(archive):
        return verify(archive, bundle=Bundle())

    def export_archive(self, *args, **kwargs):
        bundle = Bundle() if self.args.synthetic else Bundle(self.r03, self.v1_tables)
        return export(*args, **kwargs, bundle=bundle)


def main(argv=None):
    return shared.main(argv, batch_type=Batch, description=__doc__)


if __name__ == '__main__':
    raise SystemExit(main())
