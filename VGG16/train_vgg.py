import random
import torch as th
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import numpy as np
#from VGG16 import VGG16
import csv
from itertools import zip_longest
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from matplotlib.ticker import PercentFormatter
from torch.optim.lr_scheduler import MultiStepLR
from thop import profile
seed =1787
random.seed(seed)
import os
import random
import torch as th
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import numpy as np
#from VGG16 import VGG16
import csv
from itertools import zip_longest
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from matplotlib.ticker import PercentFormatter
from torch.optim.lr_scheduler import MultiStepLR

seed =1787
random.seed(seed)
import os
os.environ['PYTHONHASHSEED'] = str(seed)
th.manual_seed(seed)
th.cuda.manual_seed(seed)
th.cuda.manual_seed_all(seed)
th.backends.cudnn.deterministic = True
os.environ["CUDA_VISIBLE_DEVICES"]="1"




N = 1
batch_size_tr = 100
batch_size_te = 100
epochs = 50#300

threshold= 0.25
new_epochs=20#90-custom_epochs
#prune_percentage=[0.02]*2+[0.04]*2+[0.05]*3+[0.1]*6
prune_percentage=[0.25] + [0]*12
#th.cuda.set_device(0)
gpu = th.cuda.is_available()

if not gpu:
    print('qqqq')

else:

    transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    trainloader = th.utils.data.DataLoader(trainset, batch_size=100, shuffle=True, num_workers=2)

    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    testloader = th.utils.data.DataLoader(testset, batch_size=100, shuffle=True, num_workers=2) 


total_layers=15
total_convs=13
total_blocks=total_convs

decision_count=th.ones((total_convs))

short=False
tr_size = 50000
te_size=10000


activation = 'relu'

#tr_size = 300
#te_size=300
#short=True

if gpu:
    model=VGG16(10,activation).cuda()
else:
    model=VGG16(10,activation)
#checkpoint = th.load(MODEL_PATH)

#model.load_state_dict(checkpoint['model'])
checkpoint = th.load(MODEL_PATH, map_location='cpu')
old_sd = checkpoint['state_dict']

new_sd = {}

mapping = {
    'features.conv0': 'layer1.0',
    'features.norm0': 'layer1.1',

    'features.conv1': 'layer2.0',
    'features.norm1': 'layer2.1',

    'features.conv3': 'layer3.0',
    'features.norm3': 'layer3.1',

    'features.conv4': 'layer4.0',
    'features.norm4': 'layer4.1',

    'features.conv6': 'layer5.0',
    'features.norm6': 'layer5.1',

    'features.conv7': 'layer6.0',
    'features.norm7': 'layer6.1',

    'features.conv8': 'layer7.0',
    'features.norm8': 'layer7.1',

    'features.conv10': 'layer8.0',
    'features.norm10': 'layer8.1',

    'features.conv11': 'layer9.0',
    'features.norm11': 'layer9.1',

    'features.conv12': 'layer10.0',
    'features.norm12': 'layer10.1',

    'features.conv14': 'layer11.0',
    'features.norm14': 'layer11.1',

    'features.conv15': 'layer12.0',
    'features.norm15': 'layer12.1',

    'features.conv16': 'layer13.0',
    'features.norm16': 'layer13.1',

    'classifier.linear1': 'fc1.0',
    'classifier.norm1': 'fc1.1',

    'classifier.linear2': 'classifier.0'
}

for k, v in old_sd.items():

    new_key = k

    for old_name, new_name in sorted(mapping.items(),key=lambda x: len(x[0]),reverse=True):
    
        if k.startswith(old_name):
                new_key = k.replace(old_name, new_name)
                break

    new_sd[new_key] = v

missing, unexpected = model.load_state_dict(
    new_sd,
    strict=False
)

print("Missing:", missing)
print("Unexpected:", unexpected)

print("Checkpoint loaded successfully")

print("Pretrained model loaded successfully")

folder_name=model.create_folders(total_convs)
logger=model.get_logger(folder_name+'logger.log')

optimizer = th.optim.SGD(model.parameters(), lr=0.001,momentum=0.9, weight_decay=5e-4)
scheduler = MultiStepLR(optimizer, milestones=[80,140,230], gamma=0.1)
criterion = nn.CrossEntropyLoss()


optimizer.load_state_dict(checkpoint['optimizer'])
scheduler.load_state_dict(checkpoint['scheduler'])

best_test_acc = checkpoint['best_prec1']
epoch_loaded = checkpoint['epoch']

epoch_train_acc = best_test_acc
epoch_test_acc = best_test_acc

print("Checkpoint loaded successfully")
print("Epoch :", epoch_loaded)
print("Best Accuracy :", best_test_acc)

#ans=input("load from pretrained model= (t)true or (f)false")
'''ans='t'
if(ans=='t'):
  checkpoint = th.load('/kaggle/input/models/chinniiiii2345/vgg-16/other/default/1/cifar10_vgg_16_bn_93_96.pt')
  model.load_state_dict(checkpoint['model'])
  optimizer.load_state_dict(checkpoint['optimizer'])
  scheduler.load_state_dict(checkpoint['scheduler'])
  epoch_train_acc = checkpoint['train_acc']
  epoch_test_acc = checkpoint['test_acc']
  print('loading completed')

elif(ans=='f'):

    best_train_acc=0
    best_test_acc=0
    for n in range(N):

        #current_iteration = 0
        mi_iteration=0
        for epoch in range(epochs):
          #start=current_iteration
          train_acc=[]
          for batch_num, (inputs, targets) in enumerate(trainloader):
            if(batch_num==3 and short):
              break
            #if(batch_num%100==0):
              #print(batch_num)
            inputs = inputs.cuda()
            targets = targets.cuda()
            model.train()
            optimizer.zero_grad()
            output = model(inputs)
            loss = criterion(output, targets)
            loss.backward()
            optimizer.step()
            with th.no_grad():
              y_hat = th.argmax(output, 1)
              score = th.eq(y_hat, targets).sum()
              train_acc.append(score.item())
              #current_iteration += 1
          
          with th.no_grad():
            #model.train_accuracy.append((sum(train_acc)*100)/tr_size) 
            epoch_train_acc=  (sum(train_acc)*100)/tr_size        
            test_acc=[]
            model.eval()
            for batch_nums, (inputs2, targets2) in enumerate(testloader):
                if(batch_nums==3 and short):
                    break

                inputs2, targets2 = inputs2.cuda(), targets2.cuda()            
                output=model(inputs2)
                y_hat = th.argmax(output, 1)
                score = th.eq(y_hat, targets2).sum()
                test_acc.append(score.item())

            #model.test_accuracy.append((sum(test_acc)*100)/te_size)
            epoch_test_acc= (sum(test_acc)*100)/te_size
            if(epoch_test_acc > best_test_acc ):
              best_test_acc=epoch_test_acc
              best_train_acc=epoch_train_acc     

          #end=current_iteration
          print('\n---------------Epoch number: {}'.format(epoch),
                  '---Train accuracy: {}'.format(epoch_train_acc),
                  '----Test accuracy: {}'.format(epoch_test_acc),'--------------')
          scheduler.step()
          print(optimizer.param_groups[0]['lr'])
else:
   print('wrong ans entered')
   import sys
   sys.exit()'''
#ended_epoch=epoch
#ended_iteration=end
# =====================================================
# FLOPs BEFORE PRUNING
# =====================================================
for m in model.modules():
    if not hasattr(m, "total_ops"):
        m.register_buffer("total_ops", th.zeros(1))
    if not hasattr(m, "total_params"):
        m.register_buffer("total_params", th.zeros(1))
dummy_input = th.randn(1, 3, 32, 32).cuda()

model.eval()

flops_before, params_before = profile(
    model,
    inputs=(dummy_input,),
    verbose=False
)
for module in model.modules():
    module._forward_hooks.clear()
    module._forward_pre_hooks.clear()
print("\n" + "="*60)
print("FLOPs BEFORE PRUNING : {:.2f} MFLOPs".format(flops_before / 1e6))
print("PARAMS BEFORE PRUNING: {:.2f} M".format(params_before / 1e6))
print("="*60)
prunes=0

#_____________________Conv_layers_________________
a=[]
for layer_name, layer_module in model.named_modules():
  if(isinstance(layer_module, th.nn.Conv2d)):
    a.append(layer_module)



d=[]
for i in range(total_convs):
      d.append(a[i].weight.shape[0])

d.append(epoch_train_acc)
d.append(epoch_test_acc)


with open(folder_name+'vggPrune.csv', 'a', newline='') as myfile:
          wr = csv.writer(myfile)
          command=model.get_writerow(total_convs+2)
          eval(command)
myfile.close()

ended_epoch=0
best_train_acc=epoch_train_acc
best_test_acc=epoch_test_acc

state = {'model': model.state_dict(),
          'train_acc': best_train_acc,
          'test_acc':best_test_acc,
          'optimizer':optimizer.state_dict(),
          'scheduler':scheduler.state_dict()}
#th.save(state,folder_name+'initial_pruning.pth')

logger.info('method 2.....\n')
decision=True
best_test_acc=0.0


'''with th.no_grad():
   final_first_ele =[]
   final_n_clusters=[]
   for layer_name, layer_module in model.named_modules():
          
          if(isinstance(layer_module, th.nn.Conv2d)):
 
                  #--------clustering to find indices-------
                  
                  clusters, ele = model.cluster_weights_agglo(layer_module.weight, threshold)

                  final_clusters.append(clusters)               
                  final_first_ele.append(ele)'''


while(decision==True):


    with th.no_grad():
      
      #_________________________PRUNING_EACH_CONV_LAYER__________________________     
       
      #model.prune_filters(threshold,prunes,folder_name,prune_percentage)
      model.prune_single_layer(
        target_layer_idx=0,  
        threshold=threshold,
        prunes=prunes,
        folder_name=folder_name,
        prune_percentage=prune_percentage)
        
      # =====================================================
        # FLOPs AFTER PRUNING
        # =====================================================
      model = model.cuda()
        
      model.eval()
        
      flops_after, params_after = profile(
            model,
            inputs=(dummy_input,),
            verbose=False)
      for module in model.modules():
            module._forward_hooks.clear()
            module._forward_pre_hooks.clear()
        
      print("\n" + "="*60)
      print("FLOPs AFTER PRUNING : {:.2f} MFLOPs".format(flops_after / 1e6))
      print("PARAMS AFTER PRUNING: {:.2f} M".format(params_after / 1e6))

        
      flop_reduction = (
            (flops_before - flops_after)/ flops_before) * 100

      param_reduction = ((params_before - params_after)/ params_before) * 100

      print("FLOP REDUCTION  : {:.2f}%".format(flop_reduction))
      print("PARAM REDUCTION : {:.2f}%".format(param_reduction))
      print("="*60)
        
                   
    
    
            

      #if(th.sum(decision_count)!=0):
      if(prunes== 0):
          decision=False  
 
      prunes+=1

    d1=[]
    for i1 in range(total_convs):
      d1.append(a[i1].weight.shape[0])
    logger.info(d1)

    print('new-model starts....for ',new_epochs,' epochs')
    #print(model)
    #fine tuning
    optimizer = th.optim.SGD(model.parameters(), lr=0.001,momentum=0.9, weight_decay=5e-4)
    scheduler = MultiStepLR(optimizer, milestones=[40,70,90], gamma=0.1)
    #optimizer = th.optim.SGD(model.parameters(), lr=0.001,momentum=0.9, weight_decay=5e-4)
    #scheduler = MultiStepLR(optimizer, milestones=[40,70,90], gamma=0.1)
    
    best_train_acc = 0.0
    best_test_acc = 0.0
    best_epoch = 0
    
    for epoch in range(new_epochs):

          train_acc=[]
          test_acc=[]

          for batch_num, (inputs, targets) in enumerate(trainloader):

            if(batch_num==3 and short):
               break

            inputs = inputs.cuda()
            targets = targets.cuda()
            model= model.cuda()
            model.train()            
            optimizer.zero_grad()
            output = model(inputs)
            loss = criterion(output, targets)
            loss.backward()
            optimizer.step()
            
            with th.no_grad():

               y_hat = th.argmax(output, 1)
               score = th.eq(y_hat, targets).sum()
               train_acc.append(score.item())
     

          with th.no_grad():            


              epoch_train_acc=(sum(train_acc)*100)/tr_size
              model.eval() 
          
              for batch_idx2, (inputs2, targets2) in enumerate(testloader):
                if(batch_idx2==3 and short):
                    break
                inputs2, targets2 = inputs2.cuda(), targets2.cuda()
                output=model(inputs2)
                y_hat = th.argmax(output, 1)
                score = th.eq(y_hat, targets2).sum()
                test_acc.append(score.item())

              epoch_test_acc=(sum(test_acc)*100)/te_size
              ''''if(epoch_test_acc > best_test_acc ):
                      best_test_acc=epoch_test_acc
                      best_train_acc=epoch_train_acc
                      state = {'model': model.state_dict(),
                               'train_acc': best_train_acc,
                               'test_acc':best_test_acc,
                               'optimizer':optimizer.state_dict(),
                               'scheduler':scheduler.state_dict()}
                      th.save(state,folder_name+str(prunes)+'.pth')'''
              old_best_test = best_test_acc

              best_train_acc, best_test_acc, best_epoch = model.update_best_accuracy(
                    epoch_train_acc,
                    epoch_test_acc,
                    best_train_acc,
                    best_test_acc,
                    epoch,
                    best_epoch
                )
                
                # save only if new best found
              if best_test_acc > old_best_test:
                   state = {
                        'model': model.state_dict(),
                        'train_acc': best_train_acc,
                        'test_acc': best_test_acc,
                        'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict()
                   }

                   th.save(state, folder_name + str(prunes) + '.pth')

          #print(optimizer.param_groups[0]['lr'])
          scheduler.step()
          
          logger.info('Epoch: {}/{}---Train:{:.3f}----Test: {:.3f}\n'.format(epoch,new_epochs-1,epoch_train_acc,epoch_test_acc))
    print("\n" + "="*60)
    print("BEST TRAIN ACCURACY : {:.3f}".format(best_train_acc))
    print("BEST TEST ACCURACY  : {:.3f}".format(best_test_acc))
    print("BEST EPOCH          : {}".format(best_epoch))
    print("="*60)
          


    #----------------writing data-----------
    ended_epoch=ended_epoch+new_epochs

    d=[]
    for i in range(total_convs):
      d.append(a[i].weight.shape[0])
    d.append(best_train_acc)
    d.append(best_test_acc)
    with open(folder_name+'vggPrune.csv', 'a', newline='') as myfile:
          wr = csv.writer(myfile)
          command=model.get_writerow(total_convs+2)
          eval(command)

    myfile.close()