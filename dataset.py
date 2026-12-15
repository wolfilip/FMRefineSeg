from torch.utils.data import Dataset


class SegmentationDataset(Dataset):
    def __init__(self, root, split, args):
        """
        Args:
            root: dataset root directory (--data_root).
            split: one of "train", "val", "test".
            args: parsed training arguments (input_size, in_chans, nb_classes, ...).
        """
        self.root = root
        self.split = split
        self.train = split == "train"
        self.size = args.input_size
        self.samples = []
        raise NotImplementedError("implement SegmentationDataset in dataset.py")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        raise NotImplementedError


def build_datasets(args):
    return tuple(
        SegmentationDataset(args.data_root, split, args)
        for split in ("train", "val", "test")
    )
