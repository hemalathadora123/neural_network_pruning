import random
import torch as th
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import numpy as np
#from new_Resnet import resnet_56
import csv
from itertools import zip_longest
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from torch.optim.lr_scheduler import MultiStepLR
from thop import profile
seed =1787
random.seed(seed)
import os
os.environ['PYTHONHASHSEED'] = str(seed)
th.manual_seed(seed)
th.cuda.manual_seed(seed)
th.cuda.manual_seed_all(seed)
th.backends.cudnn.deterministic = True
th.cuda.set_device(0)
N = 1

batch_size_tr = 100
batch_size_te = 100
epochs = 30

#threshold = [0.75]*9 + [0.70]*9 + [0.65]*9 -- 1.17f 0.17p
#threshold = [0.65]*9 + [0.60]*9 + [0.55]*9 #0.47f 0.07p
#threshold = [0.50]*27
threshold = [0.45]*9 + [0.40]*9 + [0.35]*9
new_epochs=1
#prune_value = [4]*9 + [8]*9 + [20]*9
#prune_value = [4]*9 + [8]*9 + [32]*9
#prune_value = [12]*9 + [24]*9 + [48]*9
#prune_value = [4]*9 + [8]*9 + [16]*9
prune_value = [8]*9 + [20]*9 + [40]*9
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

    trainset = torchvision.datasets.CIFAR10(
    root='/kaggle/working/data',
    train=True,
    download=True,
    transform=transform_train
    )
    trainloader = th.utils.data.DataLoader(trainset, batch_size=100, shuffle=True, num_workers=2)

    testset = torchvision.datasets.CIFAR10(
    root='/kaggle/working/data',
    train=False,
    download=True,
    transform=transform_test
    )
    testloader = th.utils.data.DataLoader(testset, batch_size=100, shuffle=True, num_workers=2) 

    import shutil

    # create zip backup after successful download
    shutil.make_archive(
        '/kaggle/working/cifar10_backup',
        'zip',
        '/kaggle/working/data'
    )

print("CIFAR10 backup zip created successfully")

total_convs=9*3 #first conv also included
total_blocks=3
decision_count=th.ones((total_convs))

short=False
tr_size = 50000
te_size=10000


activation = 'relu'

#tr_size = 300
#te_size=300
#short=True

if gpu:
    model=resnet_56().cuda()
else:
    model=resnet_56()
#print(model)
folder_name=model.create_folders(total_convs)
logger=model.get_logger(folder_name+'logger.log')
#model.layer1[0].conv1= nn.Conv2d(10, 20, kernel_size=3, stride=1,padding=1, bias=False)

optimizer = th.optim.SGD(model.parameters(), lr=0.1,momentum=0.9, weight_decay=5e-4,nesterov=True)
#scheduler = MultiStepLR(optimizer, milestones=[80,150,240], gamma=0.1)
scheduler = MultiStepLR(optimizer, milestones=[91,136], gamma=0.1)
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

#ans=input("load from pretrained model= (t)true or (f)false")
ans1='t'
if(ans1=='t'):
    checkpoint = th.load(MODEL_PATH, map_location='cuda')

    if 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    elif 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
    else:
        model.load_state_dict(checkpoint)

    epoch_train_acc = 0
    epoch_test_acc = checkpoint.get('best_prec1', 0)

    best_train_acc = epoch_train_acc
    best_test_acc = epoch_test_acc

    print("Pretrained model loaded successfully")
    model.eval()

elif(ans1=='f'):

    best_train_acc=0
    best_test_acc=0

    for n in range(N):

        for epoch in range(epochs):

          train_acc=[]
          for batch_num, (inputs, targets) in enumerate(trainloader):
            if(batch_num==3 and short):
              break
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
          with th.no_grad():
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
            epoch_test_acc= (sum(test_acc)*100)/te_size
            '''if(epoch_test_acc > best_test_acc ):
              best_test_acc=epoch_test_acc
              best_train_acc=epoch_train_acc '''      

          print('\n---------------Epoch number: {}'.format(epoch),
                  '---Train accuracy: {}'.format(epoch_train_acc),
                  '----Test accuracy: {}'.format(epoch_test_acc),'--------------')
          scheduler.step()
          print(optimizer.param_groups[0]['lr'])
else:
   print('wrong ans entered')
   import sys
   sys.exit()


#_____________________Conv_layers_________________
a=[]
p=0
for layer_name, layer_module in model.named_modules():
  if(isinstance(layer_module, th.nn.Conv2d) and layer_name!='conv1' and layer_name.find('conv1')!=-1):
    #print(layer_name, threshold[p])
    p+=1
    a.append(layer_module)

macs_base=0
params_base=0
input = th.ones(1, 3, 32, 32).cuda()
macs_base, params_base = profile(model, inputs=(input, ))


macs, params = profile(model, inputs=(input, )) 
f_p= round(((1-((macs) / (macs_base)) )*100),2)
p_p= round(((1-(params / params_base))*100),2)
flops_before = macs_base
params_before = params_base


d=[]
for i in range(total_blocks):
      d.append(a[(i*9)+1].weight.shape[0]) #RESNET-56
d.append(epoch_train_acc)
d.append(epoch_test_acc)
d.append(f_p)
d.append(p_p)
with open(folder_name+'resnet56Prune.csv', 'a', newline='') as myfile:
          wr = csv.writer(myfile)
          command=model.get_writerow(total_blocks+2+2)
          eval(command)
myfile.close()

best_train_acc=epoch_train_acc
best_test_acc=epoch_test_acc

state = {'model': model.state_dict(),
          'train_acc': epoch_train_acc,
          'test_acc':epoch_test_acc,
          'optimizer':optimizer.state_dict(),
          'scheduler':scheduler.state_dict()}
#th.save(state,folder_name+'initial_pruning.pth')

logger.info('method 2.....\n')
decision=True
best_test_acc= 0.0
prunes=9999

with th.no_grad():
    from thop import profile

    #model.prune_filters(threshold,prunes,folder_name,prune_value,logger)
    #model.prune_single_layer(
    #target_layer_idx=5,   # choose layer index
    #threshold=threshold,
    #prunes=9999,
    #folder_name=folder_name,
    #prune_value=prune_value,
    #logger=logger)
    model.prune_except_target(
    target_layer_idx=5,
    threshold=threshold,
    prunes=9999,
    folder_name=folder_name,
    prune_value=prune_value,
    logger=logger
    )

    print("\n===== CHANNELS AFTER SINGLE LAYER PRUNING =====")

    conv_idx = 0
    for layer_name, layer_module in model.named_modules():
        if isinstance(layer_module, th.nn.Conv2d):
            print(
                f"Conv Layer {conv_idx}: {layer_name} | "
                f"In Channels: {layer_module.in_channels} | "
                f"Out Channels: {layer_module.out_channels}"
            )
            conv_idx += 1
    

    flops_after, params_after = profile(
        model,
        inputs=(input,),
        verbose=False
    )
    
    flop_reduction = (
        (flops_before - flops_after)
        / flops_before
    ) * 100
    
    param_reduction = (
        (params_before - params_after)
        / params_before
    ) * 100

    print("\n===== FLOP REPORT =====")
    print(f"Before FLOPs : {flops_before}")
    print(f"After FLOPs  : {flops_after}")
    print(f"Reduction %  : {flop_reduction:.2f}")
    
    print("\n===== PARAM REPORT =====")
    print(f"Before Params : {params_before}")
    print(f"After Params  : {params_after}")
    print(f"Reduction %   : {param_reduction:.2f}")
print("\n===== STARTING FINE-TUNING =====")
optimizer = th.optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9,
    weight_decay=2e-4,
    nesterov=True
)

scheduler = MultiStepLR(
    optimizer,
    milestones=[40,70,90],
    gamma=0.1
)

fine_tune_epochs = 100


best_acc = 0

for epoch in range(fine_tune_epochs):

    model.train()
    train_acc = []

    for inputs, targets in trainloader:
        inputs, targets = inputs.cuda(), targets.cuda()

        optimizer.zero_grad()
        outputs = model(inputs)

        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        with th.no_grad():
            pred = th.argmax(outputs, 1)
            score = th.eq(pred, targets).sum()
            train_acc.append(score.item())

    scheduler.step()

    # validation
    model.eval()
    test_acc = []

    with th.no_grad():
        for inputs, targets in testloader:
            inputs, targets = inputs.cuda(), targets.cuda()
            outputs = model(inputs)

            pred = th.argmax(outputs, 1)
            score = th.eq(pred, targets).sum()
            test_acc.append(score.item())

    epoch_train_acc = (sum(train_acc)*100)/tr_size
    epoch_test_acc = (sum(test_acc)*100)/te_size

    print(
        f"Epoch {epoch+1}/{fine_tune_epochs} | "
        f"Train: {epoch_train_acc:.2f} | "
        f"Test: {epoch_test_acc:.2f}"
    )

    if epoch_test_acc > best_acc:
        best_acc = epoch_test_acc

        th.save({
            'model': model.state_dict(),
            'test_acc': best_acc
        }, folder_name + "pruned_finetuned.pth")

print("Fine-tuning completed")   
print("Training and pruning completed")