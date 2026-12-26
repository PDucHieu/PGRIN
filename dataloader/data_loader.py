from PIL import Image, ImageFile
import torchvision.transforms as transforms
from torchvision.transforms import functional as TF
import torch.utils.data as data
from .image_folder import make_dataset
import random
import csv
from pathlib import Path


class CreateDataset(data.Dataset):
    def __init__(self, opt):
        self.opt = opt
        manifest = Path(opt.trainData)
        if manifest.suffix.lower() == '.csv':
            with manifest.open(newline='', encoding='utf-8-sig') as file:
                rows = list(csv.DictReader(file))
            if not rows or not {'image_path', 'mask_path', 'mask_type'} <= rows[0].keys():
                raise ValueError('Manifest must contain image_path, mask_path and mask_type')
            self.img_paths = [str(manifest.parent / row['image_path']) for row in rows]
            self.mask_paths = [str(manifest.parent / row['mask_path']) for row in rows]
            self.mask_types = [row['mask_type'] for row in rows]
            self.img_size = len(rows)
        else:
            self.img_paths, self.mask_paths, self.img_size = make_dataset(opt.trainData, opt.img_file, opt.mask_file)
            self.mask_types = [Path(opt.mask_file).name.removeprefix('mask_')] * self.img_size

    def __getitem__(self, index):
        ImageFile.LOAD_TRUNCATED_IMAGES = False
        img_path = self.img_paths[index]
        with Image.open(img_path) as source_image, Image.open(self.mask_paths[index]) as source_mask:
            img = source_image.convert('RGB')
            mask = source_mask.convert('L')
        # Official masks use values 0/1; other binary images may use 0/255.
        threshold = 1 if mask.getextrema()[1] <= 1 else 128
        mask = mask.point(lambda value: 255 if value >= threshold else 0)
        nearest = transforms.InterpolationMode.NEAREST
        if self.opt.isTrain and self.opt.resize_or_crop in ('crop', 'resize_and_crop'):
            if self.opt.resize_or_crop == 'resize_and_crop':
                img = TF.resize(img, self.opt.loadSize)
            mask = TF.resize(mask, [img.height, img.width], interpolation=nearest)
            top, left, height, width = transforms.RandomCrop.get_params(img, self.opt.fineSize)
            img = TF.crop(img, top, left, height, width)
            mask = TF.crop(mask, top, left, height, width)
        else:
            img = TF.resize(img, self.opt.fineSize)
            mask = TF.resize(mask, self.opt.fineSize, interpolation=nearest)
        if self.opt.isTrain and not self.opt.no_flip and random.random() < 0.5:
            img, mask = TF.hflip(img), TF.hflip(mask)
        return {'img': TF.to_tensor(img), 'img_path': img_path,
                'mask': TF.to_tensor(mask).repeat(3, 1, 1), 'mask_type': self.mask_types[index]}

    def __len__(self):
        return self.img_size

    def name(self):
        return 'inpainting dataset'


def dataloader(opt):
    dataset = CreateDataset(opt)
    return data.DataLoader(dataset, batch_size=opt.batchSize, shuffle=not opt.no_shuffle,
                           num_workers=int(opt.nThreads))
