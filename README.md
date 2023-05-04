#   相关工作介绍
## 1.骨折检测相关：  
##### 代码:<br> 
&emsp;&emsp;[medicaldetectiontoolkit](https://github.com/JXQI/medicaldetectiontoolkit)<br>  
##### 数据集:<br>
&emsp;&emsp;[RibFrac数据集](https://ribfrac.grand-challenge.org/overview/)   或<br>
 &emsp;&emsp;百度网盘：全部文件/1-训练数据/94-其他医学/医学数据Mura/ribfrac (百度网盘：账号 ilydouble@126.com  密码 P@ssw0rd)<br>

##### 论文:<br>
&emsp;&emsp;[用于CT图像细小骨折检测的全局注意力多任务网络方法](https://docs.qq.com/pdf/DYXpXdlJIaktMWHVR?)



## 2.眼底图像检测和眼底图像分级   
##### 数据集:<br>
&emsp;&emsp;[DDR数据集](https://github.com/nkicsl/DDR-dataset)  或<br>
&emsp;&emsp;百度网盘：全部文件/1-训练数据/94-其他医学/医学数据Mura/DDR dataset (百度网盘：账号 ilydouble@126.com  密码 P@ssw0rd)<br>
##### 论文: 
&emsp;&emsp;[微小病灶检测及眼底图像分级](https://docs.qq.com/pdf/DYWV1UFNwcFpkYXJz?)  
### 2.1 眼底图像病灶检测 
##### 代码:<br>
&emsp;&emsp;TOV_mmdetection<br>
##### 运行方式:<br>
&emsp;&emsp;检测微动脉瘤:<br>
&emsp;&emsp;`python tools/train.py configs2/TinyPerson/base/faster_rcnn_r50_fpn_1x_TinyPerson640_ma.py`<br>
&emsp;&emsp;检测所有病灶:<br>
&emsp;&emsp;`python tools/train.py configs2/TinyPerson/base/faster_rcnn_r50_fpn_1x_TinyPerson640_DDRALL.py`<br>
&emsp;&emsp;仅仅检测有分类标注的检测数据集:<br>
&emsp;&emsp;`python tools/train.py configs2/TinyPerson/base/faster_rcnn_r50_fpn_1x_TinyPerson640_ma_ImageCls.py`<br>

  
### 2.2 眼底图像分级-检测模型+Dpformer<br>
##### 代码:<br>
&emsp;&emsp;seeing-without-looking-master_new<br>
##### 运行方式:<br>
&emsp;&emsp;`python tools/train_transfomer_union.py ./configs/fcos_all_patchscores.json`<br>



### 2.3 眼底图像分级-分类模型热图+Transformer<br>
##### 代码:<br>
&emsp;&emsp;DRClassifiar<br>
##### 运行方式:<br>
&emsp;&emsp;`python tools/train_transfomer_union.py ./configs/fcos_all_patchscores.json`<br>
&emsp;&emsp;单独ResNet50分类:<br>
&emsp;&emsp;`python tools/train_model_cnn.py ./configs/resnet50_vit_cnn_224.py`<br>
&emsp;&emsp;ResNet50热图结合Transformer分类:<br>
&emsp;&emsp;`python tools/train_model_union.py ./configs/resnet50_vit_union_224.py`<br>


## 3 中日友好医学相关<br>
##### 爬虫代码:<br>
&emsp;&emsp;Sino-JapaneseFriendshipHospital-code<br>
##### OCTA数据集:<br>
&emsp;&emsp;全部文件/1-训练数据/94-其他医学/中日友好医院OCTA数据/OCTA数据 (百度网盘：账号 ilydouble@126.com  密码 P@ssw0rd)<br>
##### label-studio代码：





