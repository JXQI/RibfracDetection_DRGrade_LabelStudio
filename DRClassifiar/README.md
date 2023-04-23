# DRClassifiar
tools:  
train_model_cnn.py | 训练cnn网络  
train_model_vit.py | 训练vit分支(注意修改保存的文件名，batchsize, 不同数据集注意采样比例)  
train_model_union.py | 联合训练  
train_model_union_mse.py | 增加mse.loss

configs:  
实验序号 | 实验目的 | config文件 ｜  
0 | 训练cnn,imagesize224 | resnet50_vit_cnn_224.py | done |    
1 | 训练cnn,imagesize512 | resnet50_vit_cnn_512 | done |   
2 | 训练vit,imagesize224,layer2 | resnet_vit_vit_224.py | done |    
3 | 尝试小batchsize训练vit,方便和cnn联合训练,layer2 | resnet_vit_vit_224_batch16.py | done |    
4 | 训练vit,imagesize224,尝试layer4 | resnet_vit_vit_224_layer4 | done |    
5 | 联合训练，imagesize224 | resnet_vit_union_224.py | done |    
6 | 训练vit,imagesize512, layer2 | resnet_vit_vit_512 | TODO  |
7 | 联合训练，imagesize224, lr0001 | resnet50_vit_union_224_lr0001.py | TODO |    
8 | 训练kaggle_DR,imagesize512, DDR512预训练模型 | kaggle_train_model_cnn.py | TODO |    

  
注意事项：  
1.预训练加载模型的时候，只有第一次训练cnn的时候除去分类头加载，其他的需要改train文件  




