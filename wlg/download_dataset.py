#!/usr/bin/env python3
import sys
from pathlib import Path
from typing import List, Dict, Optional, Callable
from enum import Enum
from dataclasses import dataclass, field
import numpy as np

class DatasetType(Enum):
    """Type of dataset based on embedding source."""
    TEXT = "text"
    IMAGE = "image"
    CROSS_MODAL = "cross_modal"
    GENERIC = "generic"

@dataclass
class DatasetInfo:
    """Metadata for a dataset."""
    name: str
    num_vectors: int
    dimensions: int
    num_queries: int
    dtype: np.dtype
    distance_metric: str  # "L2" or "IP" (inner product)
    dataset_type: DatasetType
    description: str
    source_url: str
    file_format: str  # "fvecs", "bvecs", "npy", "hdf5"
    size_gb: float

    # Optional scaling for testing
    available_scales: List[str] = field(default_factory=lambda: ["full"])

    # Download URLs for different components
    base_url: Optional[str] = None
    query_url: Optional[str] = None
    groundtruth_url: Optional[str] = None


# =============================================================================
# DATASET REGISTRY
# =============================================================================

# Required datasets with max sizes as specified:
# - Wikipedia (10M)
# - MSMARCO (10M)
# - MSTURING (100M)
# - DEEP-1B (100M)
# - Text2Image (10M)
# - SIFT (100M)
# - GloVe (1M)

DATASET_REGISTRY: Dict[str, DatasetInfo] = {
    # =========================================================================
    # PRIMARY EVALUATION DATASETS (as specified)
    # =========================================================================

    "wikipedia-10m": DatasetInfo(
        name="Wikipedia-10M",
        num_vectors=10_000_000,
        dimensions=768,
        num_queries=10_000,
        dtype=np.float32,
        distance_metric="L2",
        dataset_type=DatasetType.TEXT,
        description="Wikipedia article embeddings (10M subset)",
        source_url="https://huggingface.co/datasets/Cohere/wikipedia-22-12-simple-embeddings",
        file_format="parquet",
        size_gb=29.0,
        available_scales=["1m", "10m"],
    ),

    "msmarco-10m": DatasetInfo(
        name="MSMARCO-10M",
        num_vectors=10_000_000,
        dimensions=768,
        num_queries=10_000,
        dtype=np.float32,
        distance_metric="IP",
        dataset_type=DatasetType.TEXT,
        description="MS MARCO passage embeddings (10M subset)",
        source_url="https://huggingface.co/datasets/microsoft/ms_marco",
        file_format="parquet",
        size_gb=29.0,
        available_scales=["1m", "10m"],
    ),

    "msturing-100m": DatasetInfo(
        name="MSTuring-100M",
        num_vectors=100_000_000,
        dimensions=100,
        num_queries=10_000,
        dtype=np.float32,
        distance_metric="L2",
        dataset_type=DatasetType.TEXT,
        description="Microsoft Turing ANNS dataset (100M)",
        source_url="https://learning2hash.github.io/publications/microsoftturinganns1B/",
        file_format="fbin",
        size_gb=37.5,
        base_url="https://comp21storage.blob.core.windows.net/publiccontainer/comp21/MSFT-TURING-ANNS/base1b.fbin",
        query_url="https://comp21storage.blob.core.windows.net/publiccontainer/comp21/MSFT-TURING-ANNS/query100K.fbin",
        available_scales=["1m", "10m", "100m"],
    ),

    "deep-10m": DatasetInfo(
        name="Deep-10M",
        num_vectors=10_000_000,
        dimensions=96,
        num_queries=10_000,
        dtype=np.float32,
        distance_metric="L2",
        dataset_type=DatasetType.IMAGE,
        description="Deep learning image descriptors (10M)",
        source_url="https://research.yandex.com/datasets/deep-1b",
        file_format="fbin",
        size_gb=3.6,
        base_url="https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/base.10M.fbin",
        query_url="https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/query.public.10K.fbin",
        available_scales=["10m"],
    ),

    "deep-100m": DatasetInfo(
        name="Deep-100M",
        num_vectors=100_000_000,
        dimensions=96,
        num_queries=10_000,
        dtype=np.float32,
        distance_metric="L2",
        dataset_type=DatasetType.IMAGE,
        description="Deep learning image descriptors (100M subset from 1B)",
        source_url="https://research.yandex.com/datasets/deep-1b",
        file_format="fbin",
        size_gb=35.8,
        base_url="https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/base.1B.fbin",
        query_url="https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/query.public.10K.fbin",
        available_scales=["100m"],
    ),

    "text2image-10m": DatasetInfo(
        name="Text2Image-10M",
        num_vectors=10_000_000,
        dimensions=200,
        num_queries=10_000,
        dtype=np.float32,
        distance_metric="IP",
        dataset_type=DatasetType.CROSS_MODAL,
        description="Yandex cross-modal text-to-image embeddings (10M)",
        source_url="https://research.yandex.com/datasets/text-to-image-dataset-for-billion-scale-similarity-search",
        file_format="fbin",
        size_gb=7.5,
        base_url="https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I/base.10M.fbin",
        query_url="https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I/query.public.100K.fbin",
        available_scales=["10m"],
    ),

    "sift-10k": DatasetInfo(
        name="SIFT-10K",
        num_vectors=10_000,
        dimensions=128,
        num_queries=100,
        dtype=np.float32,
        distance_metric="L2",
        dataset_type=DatasetType.IMAGE,
        description="SIFT descriptors (10K for quick testing)",
        source_url="http://corpus-texmex.irisa.fr/",
        file_format="fvecs",
        size_gb=0.005,
        # Uses same archive as sift-1m, we just load fewer vectors
        base_url="ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz",
        available_scales=["10k"],
    ),

    "sift-100m": DatasetInfo(
        name="SIFT-100M",
        num_vectors=100_000_000,
        dimensions=128,
        num_queries=10_000,
        dtype=np.float32,
        distance_metric="L2",
        dataset_type=DatasetType.IMAGE,
        description="SIFT descriptors (100M)",
        source_url="http://corpus-texmex.irisa.fr/",
        file_format="bvecs",
        size_gb=12.8,
        base_url="ftp://ftp.irisa.fr/local/texmex/corpus/bigann_base.bvecs.gz",
        available_scales=["1m", "10m", "100m"],
    ),

    "glove-100": DatasetInfo(
        name="GloVe-100-Angular",
        num_vectors=1_183_514,
        dimensions=100,
        num_queries=10_000,
        dtype=np.float32,
        distance_metric="cosine",
        dataset_type=DatasetType.TEXT,
        description="GloVe word embeddings from ANN-Benchmarks",
        source_url="http://ann-benchmarks.com/",
        file_format="hdf5",
        size_gb=0.5,
        base_url="http://ann-benchmarks.com/glove-100-angular.hdf5",
        available_scales=["1m"],
    ),

    # =========================================================================
    # ADDITIONAL DATASETS (for extended evaluation)
    # =========================================================================

    "wikipedia-35m": DatasetInfo(
        name="Wikipedia-35M",
        num_vectors=35_000_000,
        dimensions=768,
        num_queries=5_000,
        dtype=np.float32,
        distance_metric="L2",
        dataset_type=DatasetType.TEXT,
        description="Wikipedia article embeddings using sentence transformers",
        source_url="https://huggingface.co/datasets/Cohere/wikipedia-22-12-simple-embeddings",
        file_format="parquet",
        size_gb=101.0,
        available_scales=["1m", "10m", "35m"],
    ),

    "msmarco-101m": DatasetInfo(
        name="MSMARCO-101M",
        num_vectors=101_070_374,
        dimensions=768,
        num_queries=9_376,
        dtype=np.float32,
        distance_metric="IP",
        dataset_type=DatasetType.TEXT,
        description="MS MARCO passage embeddings",
        source_url="https://huggingface.co/datasets/microsoft/ms_marco",
        file_format="parquet",
        size_gb=293.0,
        available_scales=["1m", "10m", "100m"],
    ),

    "msturing-200m": DatasetInfo(
        name="MSTuring-200M",
        num_vectors=200_000_000,
        dimensions=100,
        num_queries=10_000,
        dtype=np.float32,
        distance_metric="L2",
        dataset_type=DatasetType.TEXT,
        description="Microsoft Turing ANNS dataset (full)",
        source_url="https://learning2hash.github.io/publications/microsoftturinganns1B/",
        file_format="fbin",
        size_gb=75.0,
        base_url="https://comp21storage.blob.core.windows.net/publiccontainer/comp21/MSFT-TURING-ANNS/base1b.fbin",
        query_url="https://comp21storage.blob.core.windows.net/publiccontainer/comp21/MSFT-TURING-ANNS/query100K.fbin",
        available_scales=["1m", "10m", "100m", "200m"],
    ),

    "deep1b": DatasetInfo(
        name="Deep1B",
        num_vectors=1_000_000_000,
        dimensions=96,
        num_queries=10_000,
        dtype=np.float32,
        distance_metric="L2",
        dataset_type=DatasetType.IMAGE,
        description="Deep learning image descriptors (1 billion)",
        source_url="http://sites.skoltech.ru/compvision/noimi/",
        file_format="fvecs",
        size_gb=358.0,
        base_url="https://storage.yandexcloud.net/yandex-research/ann-datasets/deep/base.1B.fbin",
        query_url="https://storage.yandexcloud.net/yandex-research/ann-datasets/deep/query.public.10K.fbin",
        groundtruth_url="https://storage.yandexcloud.net/yandex-research/ann-datasets/deep/groundtruth.public.10K.ibin",
        available_scales=["1m", "10m", "100m", "1b"],
    ),

    "text2image-100m": DatasetInfo(
        name="Text2Image-100M",
        num_vectors=100_000_000,
        dimensions=200,
        num_queries=10_000,
        dtype=np.float32,
        distance_metric="IP",
        dataset_type=DatasetType.CROSS_MODAL,
        description="Yandex cross-modal text-to-image embeddings",
        source_url="https://research.yandex.com/blog/benchmarks-for-billion-scale-similarity-search",
        file_format="fbin",
        size_gb=75.0,
        base_url="https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I/base.1B.fbin",
        query_url="https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I/query.public.100K.fbin",
        available_scales=["1m", "10m", "100m"],
    ),

    # =========================================================================
    # BigANN Challenge Datasets
    # =========================================================================

    "msturing-10m": DatasetInfo(
        name="MSTuring-10M (BigANN Streaming)",
        num_vectors=10_000_000,
        dimensions=100,
        num_queries=10_000,
        dtype=np.float32,
        distance_metric="L2",
        dataset_type=DatasetType.TEXT,
        description="MS Turing 10M subset for BigANN streaming track",
        source_url="https://github.com/harsha-simhadri/big-ann-benchmarks",
        file_format="fbin",
        size_gb=4.0,
        base_url="https://comp21storage.blob.core.windows.net/publiccontainer/comp21/streaming/msturing-10M/base.fbin",
        query_url="https://comp21storage.blob.core.windows.net/publiccontainer/comp21/streaming/msturing-10M/query.fbin",
        available_scales=["10m"],
    ),

    "yfcc-10m": DatasetInfo(
        name="YFCC-10M (BigANN Filtered)",
        num_vectors=10_000_000,
        dimensions=192,
        num_queries=100_000,
        dtype=np.uint8,
        distance_metric="L2",
        dataset_type=DatasetType.IMAGE,
        description="YFCC 100M subset with CLIP embeddings for filtered search",
        source_url="https://github.com/harsha-simhadri/big-ann-benchmarks",
        file_format="u8bin",
        size_gb=2.0,
        available_scales=["10m"],
    ),

    "yandex-t2i-10m": DatasetInfo(
        name="Yandex-T2I-10M (BigANN OOD)",
        num_vectors=10_000_000,
        dimensions=200,
        num_queries=100_000,
        dtype=np.float32,
        distance_metric="IP",
        dataset_type=DatasetType.CROSS_MODAL,
        description="Yandex Text2Image OOD dataset for cross-modal search",
        source_url="https://github.com/harsha-simhadri/big-ann-benchmarks",
        file_format="fbin",
        size_gb=8.0,
        available_scales=["10m"],
    ),

    "msmarco-splade": DatasetInfo(
        name="MSMARCO-SPLADE (BigANN Sparse)",
        num_vectors=8_841_823,
        dimensions=100_000,  # Sparse, actual non-zeros ~120
        num_queries=6_980,
        dtype=np.float32,
        distance_metric="IP",
        dataset_type=DatasetType.TEXT,
        description="MSMARCO passages encoded with SPLADE (sparse vectors)",
        source_url="https://github.com/harsha-simhadri/big-ann-benchmarks",
        file_format="csr",
        size_gb=15.0,
        available_scales=["full"],
    ),

    # =========================================================================
    # Standard ANN Benchmarks (for testing)
    # =========================================================================

    "sift-1m": DatasetInfo(
        name="SIFT-1M",
        num_vectors=1_000_000,
        dimensions=128,
        num_queries=10_000,
        dtype=np.float32,
        distance_metric="L2",
        dataset_type=DatasetType.IMAGE,
        description="SIFT descriptors for testing",
        source_url="http://corpus-texmex.irisa.fr/",
        file_format="fvecs",
        size_gb=0.5,
        base_url="ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz",
        available_scales=["1m"],
    ),

    "gist-1m": DatasetInfo(
        name="GIST-1M",
        num_vectors=1_000_000,
        dimensions=960,
        num_queries=1_000,
        dtype=np.float32,
        distance_metric="L2",
        dataset_type=DatasetType.IMAGE,
        description="GIST descriptors (high dimensional)",
        source_url="http://corpus-texmex.irisa.fr/",
        file_format="fvecs",
        size_gb=3.6,
        base_url="ftp://ftp.irisa.fr/local/texmex/corpus/gist.tar.gz",
        available_scales=["1m"],
    ),

    "glove-1.2m": DatasetInfo(
        name="GloVe-1.2M",
        num_vectors=1_183_514,
        dimensions=100,
        num_queries=10_000,
        dtype=np.float32,
        distance_metric="cosine",
        dataset_type=DatasetType.TEXT,
        description="GloVe word embeddings",
        source_url="https://nlp.stanford.edu/projects/glove/",
        file_format="txt",
        size_gb=0.5,
        available_scales=["1.2m"],
    ),
}

class DatasetDownloader:
    """Downloads and manages ANN benchmark datasets."""

    def __init__(self, data_dir: str = "./data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def get_dataset_dir(self, dataset_name: str) -> Path:
        """Get directory for a specific dataset."""
        dataset_dir = self.data_dir / dataset_name.lower().replace("-", "_")
        dataset_dir.mkdir(parents=True, exist_ok=True)
        return dataset_dir

    def download_file(self, url: str, dest_path: Path,
                     progress_callback: Optional[Callable] = None) -> bool:
        """Download a file with progress reporting."""
        if dest_path.exists():
            print(f"  File already exists: {dest_path}")
            return True

        # Ensure parent directory exists
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"  Downloading: {url}")
        print(f"  To: {dest_path}")

        # Try wget first (more reliable for large files)
        try:
            import subprocess
            result = subprocess.run(
                ['wget', '-q', '--show-progress', '-O', str(dest_path), url],
                capture_output=False
            )
            if result.returncode == 0 and dest_path.exists():
                return True
        except (subprocess.SubprocessError, FileNotFoundError):
            pass  # wget not available, try urllib

        # Fallback to urllib
        try:
            def report_progress(block_num, block_size, total_size):
                if total_size > 0:
                    percent = min(100, block_num * block_size * 100 // total_size)
                    downloaded = block_num * block_size / (1024**3)
                    total = total_size / (1024**3)
                    print(f"\r  Progress: {percent}% ({downloaded:.2f}/{total:.2f} GB)", end="")

            urllib.request.urlretrieve(url, dest_path, report_progress)
            print()  # New line after progress
            return True
        except Exception as e:
            print(f"\n  Error downloading: {e}")
            # Clean up partial download
            if dest_path.exists():
                dest_path.unlink()
            return False

    def _extract_and_rename_sift(self, archive_path: Path, dataset_dir: Path) -> bool:
        """Extract SIFT tar.gz and rename files to standard names."""
        print(f"  Extracting: {archive_path}")
        try:
            with tarfile.open(archive_path, 'r:gz') as tar:
                tar.extractall(dataset_dir)

            # SIFT archive extracts to sift/ subdirectory
            sift_dir = dataset_dir / "sift"
            if sift_dir.exists():
                # Rename files to standard names
                mappings = [
                    ("sift_base.fvecs", "base.fvecs"),
                    ("sift_query.fvecs", "query.fvecs"),
                    ("sift_groundtruth.ivecs", "groundtruth.ivecs"),
                    ("sift_learn.fvecs", "learn.fvecs"),
                ]
                for src_name, dst_name in mappings:
                    src = sift_dir / src_name
                    dst = dataset_dir / dst_name
                    if src.exists() and not dst.exists():
                        shutil.move(str(src), str(dst))
                        print(f"  Renamed: {src_name} -> {dst_name}")

                # Clean up extracted directory
                shutil.rmtree(sift_dir, ignore_errors=True)

            # Remove archive after extraction
            archive_path.unlink(missing_ok=True)
            print("  Extraction complete!")
            return True
        except Exception as e:
            print(f"  Extraction failed: {e}")
            return False

    def _extract_gzip(self, gz_path: Path, output_path: Path) -> bool:
        """Extract a .gz file."""
        print(f"  Extracting: {gz_path}")
        try:
            with gzip.open(gz_path, 'rb') as f_in:
                with open(output_path, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
            gz_path.unlink(missing_ok=True)
            print(f"  Extracted to: {output_path}")
            return True
        except Exception as e:
            print(f"  Extraction failed: {e}")
            return False

    def download_dataset(self, dataset_name: str,
                        components: List[str] = ["base", "query"]) -> Dict[str, Path]:
        """
        Download a dataset and return paths to components.

        Args:
            dataset_name: Name of the dataset to download
            components: List of components to download. Default is ["base", "query"].
                       Groundtruth is not downloaded by default since streaming
                       workloads compute it dynamically.
        """
        if dataset_name not in DATASET_REGISTRY:
            raise ValueError(f"Unknown dataset: {dataset_name}. "
                           f"Available: {list(DATASET_REGISTRY.keys())}")

        info = DATASET_REGISTRY[dataset_name]
        dataset_dir = self.get_dataset_dir(dataset_name)
        paths = {}

        print(f"\n{'='*60}")
        print(f"Downloading: {info.name}")
        print(f"{'='*60}")
        print(f"Description: {info.description}")
        print(f"Size: {info.size_gb} GB")
        print(f"Vectors: {info.num_vectors:,} x {info.dimensions}d")
        print(f"Format: {info.file_format}")
        print()

        # Check if files already exist
        base_path = dataset_dir / f"base.{info.file_format}"
        query_path = dataset_dir / f"query.{info.file_format}"

        # For HDF5, check single file
        if info.file_format == 'hdf5':
            hdf5_path = dataset_dir / "base.hdf5"
            if hdf5_path.exists():
                print("  Dataset already downloaded.")
                paths["base"] = hdf5_path
                return paths
            # Download HDF5 file
            if info.base_url:
                print(f"  Downloading HDF5 dataset from {info.base_url}...")
                dataset_dir.mkdir(parents=True, exist_ok=True)
                success = self.download_file(info.base_url, hdf5_path)
                if success and hdf5_path.exists():
                    paths["base"] = hdf5_path
                    print(f"  Downloaded to: {hdf5_path}")
                else:
                    print(f"  ERROR: Failed to download HDF5 from {info.base_url}")
            return paths

        if base_path.exists() and query_path.exists():
            print("  Dataset already downloaded and extracted.")
            paths["base"] = base_path
            paths["query"] = query_path
            return paths

        # Handle SIFT datasets (tar.gz archives)
        if info.base_url and info.base_url.endswith('.tar.gz'):
            archive_path = dataset_dir / "archive.tar.gz"
            if self.download_file(info.base_url, archive_path):
                if self._extract_and_rename_sift(archive_path, dataset_dir):
                    if base_path.exists():
                        paths["base"] = base_path
                    if query_path.exists():
                        paths["query"] = query_path
            return paths

        # Handle .gz files (need extraction)
        if info.base_url and info.base_url.endswith('.gz') and not info.base_url.endswith('.tar.gz'):
            gz_path = dataset_dir / "base.gz"
            if self.download_file(info.base_url, gz_path):
                if self._extract_gzip(gz_path, base_path):
                    paths["base"] = base_path
            # Continue to download query if available

        # Handle regular files (fbin, fvecs, etc.)
        if "base" in components and info.base_url and not base_path.exists():
            if not info.base_url.endswith('.gz'):  # Not already handled above
                print(f"  Downloading base vectors...")
                if self.download_file(info.base_url, base_path):
                    paths["base"] = base_path
                else:
                    print(f"  ERROR: Failed to download base vectors from {info.base_url}")

        if "query" in components and info.query_url:
            query_path = dataset_dir / f"query.{info.file_format}"
            if not query_path.exists():
                print(f"  Downloading query vectors...")
                if self.download_file(info.query_url, query_path):
                    paths["query"] = query_path
                else:
                    print(f"  ERROR: Failed to download query vectors from {info.query_url}")

        if "groundtruth" in components and info.groundtruth_url:
            gt_path = dataset_dir / f"groundtruth.ibin"
            if not gt_path.exists():
                if self.download_file(info.groundtruth_url, gt_path):
                    paths["groundtruth"] = gt_path

        # Verify downloads
        if base_path.exists():
            paths["base"] = base_path
        if query_path.exists():
            paths["query"] = query_path

        return paths


def print_help():
    print("Usage: python download_dataset.py <dataset_name>")
    print("Example: python download_dataset.py sift-10k")
    print()
    print("Available datasets:")
    for ds_name in DATASET_REGISTRY.keys():
        print(f"\t{ds_name}")

def main():
    if len(sys.argv) < 2:
        print_help()
        sys.exit(1)

    dataset_name = sys.argv[1]
    
    if dataset_name == "-h" or dataset_name == "--help":
        print_help()
        sys.exit(0)

    if dataset_name not in DATASET_REGISTRY:
        print(f"Unknown dataset: {dataset_name}")
        sys.exit(1)

    loader = DatasetDownloader('data/')
    
    success = loader.download_dataset(dataset_name)
    
    if success:
        print(f"Download successful: {dataset_name}")
    else:
        print(f"Failed to download {dataset_name}")

if __name__ == "__main__":
    main()