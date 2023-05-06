#   相关工作介绍
## 1.骨折检测相关：  
#### 代码:<br>
&emsp;&emsp;RibfracDetection<br>
#### 数据集:<br>
&emsp;&emsp;[RibFrac数据集](https://ribfrac.grand-challenge.org/overview/)   或<br>
 &emsp;&emsp;百度网盘：全部文件/1-训练数据/94-其他医学/医学数据Mura/ribfrac (百度网盘：账号 ilydouble@126.com  密码 P@ssw0rd)<br>
#### 论文:<br>
&emsp;&emsp;[用于CT图像细小骨折检测的全局注意力多任务网络方法](https://docs.qq.com/pdf/DYXpXdlJIaktMWHVR?)<br>
#### 复现方式:<br>
##### 1.环境配置
```shell 
git clone git@github.com:BUCT-Vision/RibfracDetection_DRGrade_LabelStudio.git<br>
cd RibfracDetection<br>
virtualenv -p python3.7 mdt
source mdt/bin/activate
python setup.py install

# 或者可以用conda自己创建（比较推荐）
```
##### 2.数据预处理

[生成切片以及将png转化为coco格式的库](https://github.com/JXQI/png2coco)

```shell
# 自行下载数据集
cd RibfracDetection
vim experiments/rifrac_RetinaNet_exp/configs.py # 修改self.raw_data_dir、self.raw_label_dir为自己的数据路径
python experiments/rifrac_RetinaNet_exp/preprocessing.py
```
##### 3.运行程序
```shell
# 训练
python exec.py --mode train --exp_source experiments/my_experiment --exp_dir path/to/experiment/directory
# 推理
python exec.py --mode test --exp_dir path/to/experiment/directory
```
##### 4.实验记录

参加详细[实验设计](https://github.com/JXQI/RibfracDetection/blob/main/%E5%AE%9E%E9%AA%8C%E8%AE%BE%E8%AE%A1.md)、[实验日志](https://github.com/JXQI/RibfracDetection/blob/main/%E5%AE%9E%E9%AA%8C%E6%97%A5%E5%BF%97.md)、[实验记录](https://github.com/JXQI/RibfracDetection/blob/main/%E5%AE%9E%E9%AA%8C%E8%AE%B0%E5%BD%95.md)


## 2.眼底图像检测和眼底图像分级   
#### 数据集:<br>
&emsp;&emsp;[DDR数据集](https://github.com/nkicsl/DDR-dataset)  或<br>
&emsp;&emsp;百度网盘：全部文件/1-训练数据/94-其他医学/医学数据Mura/DDR dataset (百度网盘：账号 ilydouble@126.com  密码 P@ssw0rd)<br>
#### 论文: 
&emsp;&emsp;[微小病灶检测及眼底图像分级](https://docs.qq.com/pdf/DYWV1UFNwcFpkYXJz?)  
### 2.1 眼底图像病灶检测 
#### 代码:<br>
&emsp;&emsp;TOV_mmdetection<br>

#### 环境配置：

```shell
conda create -n open-mmlab python=3.7 -y
conda activate open-mmlab
# install latest pytorch prebuilt with the default prebuilt CUDA version (usually the latest)
conda install -c pytorch pytorch torchvision -y
# conda install -c pytorch pytorch=1.5.0 cudatoolkit=10.2 torchvision -y
# install the latest mmcv
pip install mmcv-full --user
conda install scikit-image

# 配置需要的库
cd RibfracDetection_DRGrade_LabelStudio/TOV_mmdetection
# download code for evaluation
git clone https://github.com/yinglang/huicv/  # from github
# git clone https://gitee.com/ucas-vg/huicv  # from gitee

# install mmdetection
pip uninstall pycocotools   # sometimes need to source deactivate before, for 
pip install -r requirements/build.txt
pip install -v -e . --user  # or try "python setup.py develop" if get still got pycocotools error
```

#### 数据预处理：

```shell
# 1.下载数据
# 2.创建文件夹
cd RibfracDetection_DRGrade_LabelStudio/TOV_mmdetection
mkdir data
# 3.创建软连接
#（可以参考实验室机器该目录配置: shsun@192.168.1.28:/media/jinxiaoqiang/TOV_mmdetection  password: victoria）
ln /your_path/DDRSet/lesion_segmentation/ DDR # 只有微动脉瘤
ln /your_path/DDRSet/lesion_segmentation/ DDR_ALL # 所有病灶
ln /your_path/DDRSet/DR_grading/ DDR_CLS # 分类数据集

# 4.将png转换为coco格式
python my_tools/convert2coco_ma.py image_dir annotation_dir   maskout_dir    outjson_name 
																	# 原图路径	    mask路径		  加载标注到原图     生成的json文件
# 5.根据标注生成patch图像块（有病灶的为正样本，负样本在没有病灶的位置随机采样）
python get_patch.py **kargs  # 参数参见程序文件，有详细的注释
```

#### 运行方式:<br>

1. 检测微动脉瘤

   ```shell
   python tools/train.py configs2/TinyPerson/base/faster_rcnn_r50_fpn_1x_TinyPerson640_ma.py
   ```

2. 检测所有病灶

   ```shell
   python tools/train.py configs2/TinyPerson/base/faster_rcnn_r50_fpn_1x_TinyPerson640_DDRALL.py
   ```

3. 仅仅检测有分类标注的检测数据集

   ```shell
   python tools/train.py configs2/TinyPerson/base/faster_rcnn_r50_fpn_1x_TinyPerson640_ma_ImageCls.py
   ```


### 2.2 眼底图像分级-检测模型+Dpformer<br>
#### 代码:<br>
&emsp;&emsp;seeing-without-looking-master_new<br>

#### 数据预处理：

```shell
# 生成离线数据集：检测结果（json文件） 和 病灶位置的特征（.pt文件）
cd RibfracDetection_DRGrade_LabelStudio
python TOV_mmdetection/demo/image_demo_relation.py **xargs # 参数详见程序文件

# 对病灶位置进行切片，训练ResNet50进行假阳性减少
cd DRClassifiar
python tools/train_model_twoclasses.py configs/resnet50_twoclasses_512.py
cd ..

# 将数据集转换为可以输入的格式
cd seeing-without-looking-master_new
python preprocessing_img_patchscores.py --dataset       architecture           checkpoint
																				# train/val  maskrcnn or fastercnn		ResNet50模型文件
```

#### 运行方式:

```shell
# 训练
python tools/train_transfomer_union.py ./configs/fcos_all_patchscores.json
# 可视化分类依据
python utils/plot_headmp.py
```

### 2.3 眼底图像分级-分类模型热图+Transformer<br>
#### 代码:<br>
&emsp;&emsp;DRClassifiar<br>

#### 数据预处理：

使用DDR分类数据集

#### 运行方式:

1. 单独训练Transformer

   ```shell
   cd DRClassifiar
   python tools/train_transfomer_union.py ./configs/fcos_all_patchscores.json
   ```

2. 单独训练ResNet50分类

   ```shell
   cd DRClassifiar
   python tools/train_model_cnn.py ./configs/resnet50_vit_cnn_224.py
   ```

3. 训练ResNet50热图结合Transformer分类

   ```shell
   cd DRClassifiar
   python tools/train_model_union.py ./configs/resnet50_vit_union_224.py
   ```

4. 推理

   ```shell
   cd DRClassifiar
   python demo_cnn/demo.py config checkpoint img 
   			# 需要注意配置  model.Joint = "cam"、model.Joint = "cnn"、model.Joint = "union" 
   			#			 分别为   单独Transformer			单独CNN								联合模型
   ```

## 3 中日友好医学相关<br>

#### 爬虫代码:<br>
&emsp;&emsp;Sino-JapaneseFriendshipHospital-code<br>

#### 环境配置：

参考[环境说明文档](https://github.com/BUCT-Vision/RibfracDetection_DRGrade_LabelStudio/blob/main/Sino-JapaneseFriendshipHospital-code/%E7%8E%AF%E5%A2%83%E8%AF%B4%E6%98%8E/%E8%BF%90%E8%A1%8C%E8%AF%B4%E6%98%8E.txt)

#### 运行方式：

```shell
python get_data_mulprocesses.py  # 注意修改pool = multiprocessing.Pool(6)中的线程数
```

#### OCTA数据集:<br>
&emsp;&emsp;全部文件/1-训练数据/94-其他医学/中日友好医院OCTA数据/OCTA数据 (百度网盘：账号 ilydouble@126.com  密码 P@ssw0rd)<br>
#### label-studio代码：





