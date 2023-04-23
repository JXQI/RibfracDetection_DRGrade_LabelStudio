import os
from os.path import join
from tqdm import tqdm


def select_data(data_prefix, Grading_dataset, detectset):
    images, labels, image_name = [], [], []
    with open(join(data_prefix, Grading_dataset)) as handle:
        contents = handle.readlines()
        for content in tqdm(contents):
            img_name, label_id = content.strip().split(' ')
            # images.append(join(data_prefix, image_path, img_name))
            labels.append(int(label_id))
            image_name.append(img_name)

    select_name = os.path.splitext(Grading_dataset)[0] + "_withbox.txt"
    select_name = join(data_prefix, select_name)
    select_labels = []
    select_image_name = []
    detectset_list = [i for i in os.listdir(detectset) if i.endswith(".jpg")]
    print(select_name)
    for item in detectset_list:
        if item in image_name:
            index = image_name.index(item)
            select_labels.append(labels[index])
            select_image_name.append(image_name[index])
    with open(select_name, "w") as handle:
        for i in range(len(select_labels)):
            image, label = select_image_name[i], select_labels[i]
            handle.write("{} {}\n".format(image, label))
    print(select_name, len(select_labels))


if __name__=="__main__":
    data_prefix = "./data/DDR"
    # image_path = "train_resized_1024"
    Grading_trainset = "train.txt"
    Grading_valset = "valid.txt"
    Grading_testset = "test.txt"

    DetectSet = "/HDD-8T/jinxiaoqiang/data/Eyes/DDR/DDR-dataset/lesion_detection/image"
    # train.txt
    select_data(data_prefix, Grading_trainset, DetectSet)
    # valid.txt
    select_data(data_prefix, Grading_valset, DetectSet)
    # test.txt
    select_data(data_prefix, Grading_testset, DetectSet)
