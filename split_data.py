import os
import shutil
import random 
from pathlib import Path

#NOTE:
#this script is using shutil.move which moves the images permanently from the original PetImages folder
#re-download the dataset if you need to re-split, consider using shutil.copy()


CAT_SOURCE = "PetImages/Cat"
DOG_SOURCE = "PetImages/Dog"

TRAIN_CAT = "data/train/cat"
TRAIN_NOT_CAT = "data/train/not_cat"
VALIDATION_CAT = "data/validation/cat"
VALIDATION_NOT_CAT = "data/validation/not_cat"


# """Ensure directory exists(includng parents using pathlib)"""
# def ensure_dir(path):
#     Path(path).mkdir(parents=True, exist_ok=True)

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def split_move(source, train_dir, validation_dir, split=0.2):
    ensure_dir(train_dir)
    ensure_dir(validation_dir)

    images = []

    for f in os.listdir(source): 
        full_path = os.path.join(source, f)
        if os.path.isfile(full_path):
            images.append(f)

    random.shuffle(images)

    #split
    split_index = int(len(images) * split) #20%
    train_images = images[split_index:]
    validation_images = images[:split_index]

    #move 
    moved_train = 0
    moved_val = 0

    for img in train_images:
        src_path = os.path.join(source, img)
        dst_path = os.path.join(train_dir, img)
        shutil.move(src_path, dst_path)
        moved_train += 1


    for img in validation_images:
        src_path = os.path.join(source, img)
        dst_path = os.path.join(validation_dir, img)
        shutil.move(src_path, dst_path)
        moved_val +=1 

    print(f"moved {moved_train} images to {train_dir}")
    print(f"moved {moved_val} images into {validation_dir}")



for folder in ["data/train", "data/validation"]:
    ensure_dir(folder)

split_move(CAT_SOURCE, TRAIN_CAT, VALIDATION_CAT)
split_move(DOG_SOURCE, TRAIN_NOT_CAT, VALIDATION_NOT_CAT)


