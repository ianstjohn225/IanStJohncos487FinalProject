"""Takes in a collection and builds an index for the ColBERT model"""
import argparse
from colbert import Indexer
from colbert.infra import Run, RunConfig, ColBERTConfig

def build_index(collection_path, index_name, checkpoint, overwrite=True):
    run_config = RunConfig(nranks=1, experiment = "checkthat_dense")
    with Run().context(run_config):
        config = ColBERTConfig(doc_maxlen=256, query_maxlen=96, nbits=2, dim=128)
        indexer = Indexer(checkpoint=checkpoint, config = config)
        indexer.index(name = index_name, collection = collection_path, overwrite = overwrite)

if __name__ == "__main__":    
    parser = argparse.ArgumentParser(description="Builds index for ColBERT")

    parser.add_argument("--collection_path", default="data/collection.tsv", help="Path for the collections input")
    parser.add_argument("--index_name", "-i", default="checkthat_colbertv2", help="Name of the model index output file")
    parser.add_argument("--checkpoint", default="colbert-ir/colbertv2.0", help="Name of ColBERT checkpoint")
    parser.add_argument("--nranks", type=int, default=1, help="Number of distributed indexing workers")
    parser.add_argument("--resume", action="store_true", help="Resume indexing an unchanged collection")

    args = parser.parse_args()
    collection_path = args.collection_path
    index_name = args.index_name
    checkpoint = args.checkpoint
    nranks = args.nranks
    build_index(collection_path, index_name, checkpoint, overwrite="resume" if args.resume else True)