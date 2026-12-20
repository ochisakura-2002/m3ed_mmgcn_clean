"""Four fresh, paired graph runs, separate from the previous role experiment."""

from scripts.runtime.multidag_cl_turn_graph import bundle
from scripts.runtime.multidag_cl_turn_graph.evidence import prepare
from scripts.runtime.multidag_cl_turn_graph.runtime import GraphTrial
from scripts.workflows.benchmarks.run_merc_role_history import Study, main


class GraphStudy(Study):
    @staticmethod
    def initialization(receipt, mode):
        return receipt["initializations"][mode]


STUDY = GraphStudy("merc_turn_graph", "turn_graph_2026", "turn_graph_", prepare, GraphTrial, bundle)


if __name__ == "__main__":
    main(study=STUDY)
