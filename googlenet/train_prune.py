import random
from GoogLeNet import GoogLeNet
#from thop import profile
import torch as th
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import numpy as np
import torch.nn.utils.prune as prune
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
epochs = 1#300

threshold = 0.75
new_epochs=50#90-custom_epochs
#prune_percentage=[0.02]*2+[0.04]*2+[0.05]*3+[0.1]*6
#prune_percentage=[0.15]*56
#th.cuda.set_device(0)
prune_percentage=[0.10]*10 + [0.15]*20 + [0.20]*26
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

    trainset = torchvision.datasets.CIFAR10(root='/kaggle/input/datasets/pankrzysiu/cifar10-python', train=True, download=False, transform=transform_train)
    trainloader = th.utils.data.DataLoader(trainset, batch_size=100, shuffle=True, num_workers=2)

    testset = torchvision.datasets.CIFAR10(root='/kaggle/input/datasets/pankrzysiu/cifar10-python', train=False, download=False, transform=transform_test)
    testloader = th.utils.data.DataLoader(testset, batch_size=100, shuffle=True, num_workers=2)


total_layers=15
a=[]
for layer_name, layer_module in model.named_modules():
  if(isinstance(layer_module, th.nn.Conv2d)):
    a.append(layer_module)
total_convs = len(a)
#total_convs=13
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
    model = GoogLeNet(num_clasess=10).cuda()
else:
    model=GoogLeNet(100,activation)

folder_name=model.create_folders(total_convs)
logger=model.get_logger(folder_name+'logger.log')

optimizer = th.optim.SGD(model.parameters(), lr=0.001,momentum=0.9, weight_decay=5e-4)
scheduler = MultiStepLR(optimizer, milestones=[80,140,230], gamma=0.1)
criterion = nn.CrossEntropyLoss()
ans='t'
#ans=input("load from pretrained model= (t)true or (f)false")
if(ans=='t'):
    
    

    checkpoint = th.load(MODEL_PATH)
    

    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    elif 'model' in checkpoint:
        state_dict = checkpoint['model']
    else:
        state_dict = checkpoint
    
    # remove DataParallel prefix if exists
    new_state_dict = {}

    for k, v in state_dict.items():
        if k.startswith("module."):
            k = k[7:]
        new_state_dict[k] = v
    
    state_dict = new_state_dict
    
    # remove classifier weights
    if "linear.weight" in state_dict:
        del state_dict["linear.weight"]
    
    if "linear.bias" in state_dict:
        del state_dict["linear.bias"]

    missing, unexpected = model.load_state_dict(
        state_dict,
        strict=False
    )
    
    print("Missing Keys:", missing)
    print("Unexpected Keys:", unexpected)

    epoch_train_acc = checkpoint.get('train_acc', 0)
    epoch_test_acc = checkpoint.get('test_acc', 0)

    print("Pretrained model loaded successfully")
    # Freeze all layers
    for param in model.parameters():
        param.requires_grad = False
    
    # Train only final classifier
    '''for param in model.linear.parameters():
        param.requires_grad = True
    classifier_optimizer = th.optim.SGD(
        model.linear.parameters(),
        lr=0.001,
        momentum=0.9
    )
    print("\nTraining classifier before baseline...\n")

    for epoch in range(10):
    
        model.train()
    
        train_acc = []
    
        for batch_num, (inputs, targets) in enumerate(trainloader):
    
            inputs = inputs.cuda()
            targets = targets.cuda()
    
            classifier_optimizer.zero_grad()
    
            output = model(inputs)
    
            loss = criterion(output, targets)
    
            loss.backward()
    
            classifier_optimizer.step()
            with th.no_grad():
                y_hat = th.argmax(output, 1)
    
                score = th.eq(
                    y_hat,
                    targets
                ).sum()
    
                train_acc.append(score.item())
    
        epoch_acc = (
            sum(train_acc) * 100
        ) / tr_size
    
        print(
            "Classifier Epoch {} Acc: {:.3f}%".format(
                epoch,
                epoch_acc
            )
        )
    for param in model.parameters():
        param.requires_grad = True

    model.eval()

    baseline_test_acc = []
    baseline_train_acc = []

    with th.no_grad():

        # Train accuracy
        for batch_num, (inputs, targets) in enumerate(trainloader):

            if batch_num == 3 and short:
                break

            inputs = inputs.cuda()
            targets = targets.cuda()

            output = model(inputs)

            y_hat = th.argmax(output, 1)

            score = th.eq(y_hat, targets).sum()

            baseline_train_acc.append(score.item())

        # Test accuracy
        for batch_num, (inputs, targets) in enumerate(testloader):

            if batch_num == 3 and short:
                break

            inputs = inputs.cuda()
            targets = targets.cuda()

            output = model(inputs)

            y_hat = th.argmax(output, 1)

            score = th.eq(y_hat, targets).sum()

            baseline_test_acc.append(score.item())

    epoch_train_acc = (
        sum(baseline_train_acc) * 100
    ) / tr_size

    epoch_test_acc = (
        sum(baseline_test_acc) * 100
    ) / te_size

    print("\n" + "="*50)
    print(
        "BASELINE TRAIN ACCURACY: {:.3f}%".format(
            epoch_train_acc
        )
    )
    print(
        "BASELINE TEST ACCURACY : {:.3f}%".format(
            epoch_test_acc
        )
    )
    print("="*50)'''
          
          
          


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
            # if(batch_num%100==0):
            #   print(batch_num)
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
            '''if(epoch_test_acc > best_test_acc ):
              best_test_acc=epoch_test_acc
              best_train_acc=epoch_train_acc '''      

          #end=current_iteration
          print('\n---------------Epoch number: {}'.format(epoch),
                  '---Train accuracy: {}'.format(epoch_train_acc),
                  '----Test accuracy: {}'.format(epoch_test_acc),'--------------')
          scheduler.step()
          print(optimizer.param_groups[0]['lr'])
else:
   print('wrong ans entered')
   import sys
   sys.exit()

#ended_epoch=epoch
#ended_iteration=end
# =====================================================
# FLOPs BEFORE PRUNING
# =====================================================

dummy_input = th.randn(1, 3, 32, 32).cuda()

model.eval()

#from flops_counter import count_flops

flops_before = count_flops(model)

params_before = sum(
    p.numel() for p in model.parameters()
)

print("\n" + "="*60)
print("FLOPs BEFORE PRUNING : {:.2f} MFLOPs".format(flops_before / 1e6))
print("PARAMS BEFORE PRUNING: {:.2f} M".format(params_before / 1e6))
print("="*60)
prunes = [0] * total_convs

#_____________________Conv_layers_________________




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
#decision=True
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



    
                    
    
'''print("\nSTARTING ONE-SHOT PRUNING")

with th.no_grad():
    
        model.prune_filters(
            threshold,
            prunes,
            folder_name,
            prune_percentage
        )
    
        model = model.cuda()
    
        model.eval()
    
        dummy = th.randn(1,3,32,32).cuda()
    
        out = model(dummy)
    
        print("Output shape:", out.shape)
    
        flops_after, params_after = profile(
            model,
            inputs=(dummy_input,),
            verbose=False
        )
    
        print("\n" + "="*60)
        print("FLOPs AFTER PRUNING : {:.2f} MFLOPs".format(flops_after / 1e6))
        print("PARAMS AFTER PRUNING: {:.2f} M".format(params_after / 1e6))

        flop_reduction = (
            (flops_before - flops_after)
            / flops_before
        ) * 100
    
        param_reduction = (
            (params_before - params_after)
            / params_before
        ) * 100
    
        print("FLOP REDUCTION  : {:.2f}%".format(flop_reduction))
        print("PARAM REDUCTION : {:.2f}%".format(param_reduction))
        print("="*60)

d1=[]
for i1 in range(total_convs):
    d1.append(a[i1].weight.shape[0])
    #logger.info(d1)

print('new-model starts....for ',new_epochs,' epochs')
    #print(model)

optimizer = th.optim.SGD(model.parameters(), lr=0.01,momentum=0.9, weight_decay=5e-4)
scheduler = MultiStepLR(optimizer, milestones=[40,70,90], gamma=0.1)
    #optimizer = th.optim.SGD(model.parameters(), lr=0.001,momentum=0.9, weight_decay=5e-4)
    #scheduler = MultiStepLR(optimizer, milestones=[40,70,90], gamma=0.1)
   
best_test_acc=0.0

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
              if(epoch_test_acc > best_test_acc ):
                      best_test_acc=epoch_test_acc
                      best_train_acc=epoch_train_acc
                      state = {'model': model.state_dict(),
                               'train_acc': best_train_acc,
                               'test_acc':best_test_acc,
                               'optimizer':optimizer.state_dict(),
                               'scheduler':scheduler.state_dict()}
                      th.save(state,folder_name+str(prunes)+'.pth')

          #print(optimizer.param_groups[0]['lr'])
          scheduler.step()
         
          logger.info('Epoch: {}/{}---Train:{:.3f}----Test: {:.3f}\n'.format(epoch,new_epochs-1,epoch_train_acc,epoch_test_acc))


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
    #-------------------------end writing data---------------

from zipfile import ZipFile
import os,glob

directory = os.path.dirname(os.path.realpath(__file__)) #location of running file
file_paths = []
os.chdir(directory)
for filename in glob.glob("*.py"):
filepath = os.path.join(directory, filename)
file_paths.append(filepath)
   
#print(filename)

print('Following files will be zipped:')
for file_name in file_paths:
print(file_name)
saving_loc = folder_name #location of results
os.chdir(saving_loc)
# writing files to a zipfile
with ZipFile('python_files.zip','w') as zip:
# writing each file one by one
for file in file_paths:
zip.write(file)
print("Training and pruning completed")'''



print("\nSTARTING ONE-SHOT PRUNING")

with th.no_grad():
    

    model.prune_filters(
        threshold,
        prunes,
        folder_name,
        prune_percentage
    )
    '''model.prune_except_target(
        target_block_name="inception_c4",
        threshold=threshold,
        prunes=prunes,
        logger=logger
    )'''

    model = model.cuda()
    model.eval()

    dummy = th.randn(1,3,32,32).cuda()

    try:
        out = model(dummy)
        print("Output shape:", out.shape)
    except Exception as e:
        print(e)

    flops_after = count_flops(model)
    params_after = sum(p.numel() for p in model.parameters())

    print("\n" + "="*60)
    print("FLOPs AFTER PRUNING : {:.2f} MFLOPs".format(flops_after / 1e6))
    print("PARAMS AFTER PRUNING: {:.2f} M".format(params_after / 1e6))

    flop_reduction = (
        (flops_before - flops_after) /
        flops_before
    ) * 100

    param_reduction = (
        (params_before - params_after) /
        params_before
    ) * 100

    print("FLOP REDUCTION  : {:.2f}%".format(flop_reduction))
    print("PARAM REDUCTION : {:.2f}%".format(param_reduction))
    print("="*60)

d1 = []
for i1 in range(total_convs):
    d1.append(a[i1].weight.shape[0])

print('new-model starts....for', new_epochs, 'epochs')

optimizer = th.optim.SGD(
    model.parameters(),
    lr=0.001,
    momentum=0.9,
    weight_decay=1e-4
)

scheduler = MultiStepLR(
    optimizer,
    milestones=[40,70,90],
    gamma=0.1
)

best_test_acc = 0.0

for epoch in range(new_epochs):

    train_acc = []
    test_acc = []

    for batch_num, (inputs, targets) in enumerate(trainloader):

        if batch_num == 3 and short:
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

            score = th.eq(
                y_hat,
                targets
            ).sum()

            train_acc.append(
                score.item()
            )

    with th.no_grad():

        epoch_train_acc = (
            sum(train_acc) * 100
        ) / tr_size

        model.eval()

        for batch_idx2, (inputs2, targets2) in enumerate(testloader):

            if batch_idx2 == 3 and short:
                break

            inputs2 = inputs2.cuda()
            targets2 = targets2.cuda()

            output = model(inputs2)

            y_hat = th.argmax(
                output,
                1
            )

            score = th.eq(
                y_hat,
                targets2
            ).sum()

            test_acc.append(
                score.item()
            )

        epoch_test_acc = (
            sum(test_acc) * 100
        ) / te_size

        if epoch_test_acc > best_test_acc:

            best_test_acc = epoch_test_acc
            best_train_acc = epoch_train_acc

            state = {
                'model': model.state_dict(),
                'train_acc': best_train_acc,
                'test_acc': best_test_acc,
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict()
            }

            th.save(
                state,
                folder_name + "oneshot_pruned.pth"
            )

    scheduler.step()

    logger.info(
        'Epoch: {}/{}---Train:{:.3f}----Test:{:.3f}\n'.format(
            epoch,
            new_epochs - 1,
            epoch_train_acc,
            epoch_test_acc
        )
    )

ended_epoch += new_epochs

d = []

for i in range(total_convs):
    d.append(a[i].weight.shape[0])

d.append(best_train_acc)
d.append(best_test_acc)

with open(
    folder_name + 'vggPrune.csv',
    'a',
    newline=''
) as myfile:

    wr = csv.writer(myfile)

    command = model.get_writerow(
        total_convs + 2
    )

    eval(command)

    print("Training and pruning completed")