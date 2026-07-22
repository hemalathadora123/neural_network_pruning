import torch as th
import torch.nn as nn
import torch.nn.init as init
from numpy.linalg import norm
#import pandas as pd
import numpy as np
import logging
import csv
from time import localtime, strftime
import os
from sklearn.cluster import AgglomerativeClustering
from sklearn.cluster import MeanShift, estimate_bandwidth
import scipy.cluster.hierarchy as hcluster
import scipy.cluster.hierarchy as hac
import scipy.cluster.hierarchy as fclusterdata
import time
from sklearn.preprocessing import normalize
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import pairwise_distances
from sklearn.cluster import KMeans
import math

class Network():
    def weight_init(self, m):
        if isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d):
            if self.a_type == 'relu':
                init.kaiming_normal_(m.weight.data, nonlinearity=self.a_type) #Because ReLU changes variance.Kaiming initialization stabilizes gradients.                init.constant_(m.bias.data, 0)
            elif self.a_type == 'leaky_relu':
                init.kaiming_normal_(m.weight.data, nonlinearity=self.a_type)
                init.constant_(m.bias.data, 0) # Sets bias to zero
            elif self.a_type == 'tanh':
                g = init.calculate_gain(self.a_type) #calculates the gain factor
                #We calculate the gain factor to keep the variance of activations stable as data moves through deep neural networks.
                #Maintain: Var(output)≈Var(input) across layers.
                init.xavier_uniform_(m.weight.data, gain=g)
                init.constant_(m.bias.data, 0)
            elif self.a_type == 'sigmoid':
                g = init.calculate_gain(self.a_type)
                init.xavier_uniform_(m.weight.data, gain=g)
                init.constant_(m.bias.data, 0)
            else:
                raise
                return NotImplemented


    '''def create_folders(self,total_convs):
    
      main_dir=strftime("/Results/%b%d_%H:%M:%S%p", localtime() )+"_Res56/"
      import os
      current_dir =  os.path.abspath(os.path.dirname(__file__))
      par_dir = os.path.abspath(current_dir + "/../")
      parent_dir=par_dir+main_dir
      for i in range(total_convs):
        path1=os.path.join(parent_dir, "conv"+str(i+1))
        os.makedirs(path1)
      os.makedirs(parent_dir)
    
      return parent_dir'''

    def create_folders(self,total_convs):
    
      main_dir="/kaggle/working/Results/"
      os.makedirs(main_dir, exist_ok=True)
    
      return main_dir
    
    def get_writerow(self,k):
    
      s='wr.writerow(['
      for i in range(k):
          s=s+'d['+str(i)+']'
          if(i<k-1):
             s=s+','
          else:
             s=s+'])'
      return s
    
    def get_logger(self,file_path):
        logger = logging.getLogger("gal")
        logger.setLevel(logging.INFO)

        # prevent duplicate handlers
        if logger.hasHandlers():
            logger.handlers.clear()
    
        log_format = '%(asctime)s | %(message)s'
        formatter = logging.Formatter(
            log_format,
            datefmt='%m/%d %I:%M:%S %p'
        )
    
        file_handler = logging.FileHandler(file_path)
        file_handler.setFormatter(formatter)
    
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
    
        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)

        return logger
    
    
    # main pruning algorithm
    
    
    def cluster_weights_agglo(self,weight, threshold,prunes,folder_name,conv_layer,prune_count,logger, layer_name=None,first=False, average=True):
        print("first =", first)
        print("\n")
        print("="*80)
        print("LAYER NAME :", layer_name)
        print("CONV INDEX :", conv_layer)
        print("WEIGHT SHAPE :", weight.shape)
        print("="*80)
        rem= prune_count
        #t0 = time.time()
        #print(type(weight))
        #print('1...',weight.shape)
        weight = weight.T #To make filters row-wise vectors
        #print('1...',weight.shape, type(weight))
        weight = normalize(weight, norm='l2', axis=1)
        #print('2...',weight.shape)
        threshold =  1.0-threshold   # Conversion to distance measure
        #clusters = hcluster.fclusterdata(weight, threshold, criterion="distance", metric='cosine', depth=1, method='centroid')
        #z = hac.linkage(weight, metric='cosine', method='complete')
        z = hac.linkage(weight, metric='cosine', method='average')
    
        #print('z.......',len(z))
        labels = hac.fcluster(z, threshold, criterion="distance")
        num_clusters = len(np.unique(labels))
    
        kmeans = KMeans(  n_clusters=num_clusters,  random_state=1787,n_init=10)
    
        kmeans.fit(weight)
    
        labels = kmeans.labels_
        #print('lables...',labels)
        
    
    
       
        #print('sorted lables...',len(labels),np.sort(labels))
    
        labels_unique = np.unique(labels)
        #print('labels_unique...',labels_unique.shape,labels_unique)
        n_clusters_ = len(labels_unique)

        a=np.array(labels)
        #print('a....',a)
        sort_idx = np.argsort(a)
        #print('sorted idx...',len(sort_idx), sort_idx)
        a_sorted1 = a[sort_idx]
        #print('a_sorted...',len(a_sorted1), a_sorted1, type(a_sorted1))
    
    
        if(first==False): # retain ONLY 1 from each cluster one shot
    
            unq_first = np.concatenate(([True], a_sorted1[1:] != a_sorted1[:-1]))
            #print('unq_first...',len(unq_first), unq_first)
    
            unq_items = a_sorted1[unq_first]
            unq_count = np.diff(np.nonzero(unq_first)[0])
            unq_idx = np.split(sort_idx, np.cumsum(unq_count))
            first_ele = [unq_idx[idx][-1] for idx in range(len(unq_idx))] #Keeps one filter from each cluster.
        else: # retain % of filters from each cluster
            #cluster generation
            a=np.array(labels)

            sort_idx=np.argsort(a)
            
            a_sorted=np.sort(a)
            
            filters=[]
            
            temp=[]
            
            for i in range(len(a_sorted)):
            
                if i==len(a_sorted)-1:
            
                    temp.append(sort_idx[i])
            
                    filters.append(temp)
    
                elif a_sorted[i]!=a_sorted[i+1]:
            
                    temp.append(sort_idx[i])
        
                    filters.append(temp)
            
                    temp=[]
            
                else:
            
                    temp.append(sort_idx[i])
    
            #sort filters inside the clusters
            cluster_sorted=[]
    
            cluster_scores=[]
            
            for cluster in filters:
            
                l1_list=[]
            
                for f in cluster:
        
                    l1=np.linalg.norm(weight[f],1)
            
                    l1_list.append((f,l1))
            
                l1_list=sorted(
                    l1_list,
                    key=lambda x:x[1],
                    reverse=True
                )
    
                sorted_filters=[x[0] for x in l1_list]
            
                cluster_sorted.append(sorted_filters)
            
                cluster_scores.append(l1_list[0][1])
                #sort the clusterss
            cluster_sorted = [
            x for _,x in sorted(zip(cluster_scores,cluster_sorted),key=lambda z:z[0],reverse=True)]
            #actual logic
            result=[]

            for i in range(len(cluster_sorted)-1):
            
                current_cluster=cluster_sorted[i]
            
                next_cluster=cluster_sorted[i+1]
            
                current_best=current_cluster[0]
            
                result.append(current_best)
            
                F = weight[current_best].reshape(-1,1)
    
                G = weight[next_cluster].T
                
                F_norm = normalize(F, axis=0)
                
                G_norm = normalize(G, axis=0)
                
                V = np.matmul(F_norm.T, G_norm)
            
                #print("F Shape :", F.shape)
                #print("G Shape :", G.shape)
                #print("V Shape :", V.shape)
                
                
                V_abs=np.abs(V)
    
                col_max=np.max(V_abs,axis=0)
                #print("\nColumn Max Values")
    
                #print(col_max)
            
                best_idx=np.argmin(col_max)
            
                selected_filter=next_cluster[best_idx]
                #print("\nBest Index :", best_idx)
    
                #print("Selected Filter :", selected_filter)
                result.append(selected_filter)
                first_ele=list(dict.fromkeys(result))
            '''highest=[] #Stores highest L1 norm in each cluster.
            a_sorted= np.sort(labels)
            val2= sort_idx
            temp=[] 
            filters=[]      
            #_______For getting each cluster as a sublist__________________
            #Each sublist = one cluster.
            for i in range(len(a_sorted)):
    		   
                val=a_sorted[i]
    	
                if (i== len(a_sorted)-1 ):
                      temp.append(val2[i])
                      filters.append(temp)
                      temp=[]
    			
                elif(i!= len(a_sorted)-1 and (val != a_sorted[i+1])):
                      temp.append(val2[i])
                      filters.append(temp)
                      temp=[]
                else:
                      temp.append(val2[i])
            #print(filters) #____________contains each cluster as a sublist_______
    
    
            #__________for sorting within each cluster based on each weighs L1/L2 norm __________
            l1_norms=[]
            for i in range(len(filters)):
               temp=[]
               for f in filters[i]:
                 temp.append(norm(weight[f],1)) #L1-norm
               l1_norms.append(np.around(temp,3))  
    
            sorted_filters=[]
            for i in range(len(filters)):
                 sorted_filters.append( [x for _,x in sorted(zip(l1_norms[i],filters[i]))])
                 #print('l1_norms[i].....',l1_norms[i],'...filters[i]..',filters[i],'....sorted_filters[i].....',sorted_filters[i],'...max..',[max(l1_norms[i])])#______l1_norms is not sorted and filters is sorted____________
    
                 highest.extend([max(l1_norms[i])]) #____CONDITION FOR SELCTING WITHIN EACH CLUSTER___
    
    
            #______________plot histogram______'''
            '''for i in range(len(l1_norms)):
                 plt.hist(l1_norms[i], weights=np.ones(len(l1_norms[i])) / len(l1_norms[i]))
                 plt.gca().yaxis.set_major_formatter(PercentFormatter(1))
                 plt.savefig(folder_name+"/c"+str(i+1)+".png")
                 plt.clf()
                 plt.cla()
                 plt.close()'''
    
    
            '''#_________SORTING AMONG CLUSTERS_____________
            cluster_imp_sorted_filters=[]
            #cluster_imp_sorted_filters.extend( [x for _,x in sorted(zip(highest,sorted_filters))] )#___filters in each cluser sorted based on l1 norm___
            cluster_imp_sorted_filters.extend( [x for _,x in sorted(zip(highest,filters))] ) #___filters in each cluser are random___
            logger.info(cluster_imp_sorted_filters)'''

            #__________for printing__________________
            '''print('+++++++++++')
            for i in range(len(cluster_imp_sorted_filters)):
                 juju=[]
                 for k in cluster_imp_sorted_filters[i]:
                     juju.append(norm(weight[k],1))
                 print('set...', cluster_imp_sorted_filters[i],'...highest...',max(juju),'...l1_calc...',juju)'''
            #__________END PRinting_____________________
    
    
            '''filters= cluster_imp_sorted_filters#[0] #Methods 1,2,3,4
            #filters=sorted_filters #Method_original_l1_norm
            #filters= filters #Method_original_random
    
            ele=[]
            flattened_filters = [item for sublist in filters for item in sublist]'''
    
            #_____Method1______
            '''ele= flattened_filters[math.ceil(rem):]'''

            #________Method2____
            '''retain_indexes=[]
            index_count=0
    
            for sub_filters in filters:
                #print(rem)
                if(rem>0):
                   if(rem < len(sub_filters)):
                      index_count= index_count + rem
                      rem= rem - len(sub_filters[:rem])
                      #print('1...',index_count,'....',rem)
                      break
                      
                   elif(rem >= len(sub_filters)):
                      if(len(sub_filters)==1):
                          retain_indexes.extend([sub_filters[-1]])
                          index_count= index_count + len(sub_filters)
                          #print('3...',index_count,'....',rem)
                      else:
                          retain_indexes.append(sub_filters[-1])
                          rem= rem - len(sub_filters)+1
                          index_count= index_count + len(sub_filters)
                          #print('2...',index_count,'....',rem)
    
            retain_indexes.extend(flattened_filters[index_count:])
            ele= retain_indexes'''
    
    
    
            #_____Method3_____
            '''retain_indexes=[]
            index_count=0
    
            for sub_filters in filters:
                #print(rem)
                if(rem>0):
                   if(rem < len(sub_filters)):
                      #retain_indexes.extend(sub_filters[rem:])
                      index_count= index_count + len(sub_filters)
                      rem= rem - len(sub_filters)
                      print('1...',index_count,'....',rem)
                      break
                      
                   elif(rem >= len(sub_filters)):
                      if(len(sub_filters)==1):
                          #retain_indexes.extend([sub_filters[-1]])
                          rem=rem-1
                          index_count= index_count + len(sub_filters)
                          print('3...',index_count,'....',rem)
                      else:
                          #retain_indexes.append(sub_filters[-1])
                          rem= rem - len(sub_filters)
                          index_count= index_count + len(sub_filters)
                          print('2...',index_count,'....',rem)
    
            retain_indexes.extend(flattened_filters[index_count:])
            ele= retain_indexes'''
    
    
            #_______Method4____
            '''retain_indexes=[]
            index_count=0
    
            for sub_filters in filters:
                #print(rem)
                if(rem>0):
                   if(rem < len(sub_filters)):
                     
                      retain_indexes.extend([sub_filters[-1]])
                      index_count= index_count + len(sub_filters)
                      rem= rem - len(sub_filters)
                      print('1...',index_count,'....',rem)
                      break
                     
                   elif(rem >= len(sub_filters)):
                      if(len(sub_filters)==1):
                          retain_indexes.extend([sub_filters[-1]])
                          #rem=rem-1
                          index_count= index_count + len(sub_filters)
                          print('3...',index_count,'....',rem)
                      else:
                          retain_indexes.append(sub_filters[-1])
                          rem= rem - len(sub_filters) +1
                          index_count= index_count + len(sub_filters)
                          print('2...',index_count,'....',rem)
    
            retain_indexes.extend(flattened_filters[index_count:])
            ele= retain_indexes'''
    
    
            #_____original_l1norm_______
            '''for j in range(len(filters)):
                #print('------',weight[j].shape)
                #print('total in cluster=',len(filters[j]),'..........',filters[j],' norms=', l1_norms[j])
                if(len(filters[j])==1):
                  cut=0
                else:
                  cut= math.ceil(len(filters[j])/2) #prune 25% only
    
                retain_filters= filters[j][cut:]
                ele.extend(retain_filters)'''
    
            #_______original_random_______
            '''for j in range(len(filters)):
    
                if(len(filters[j])==1):
                  cut=0
                else:
                  cut= math.ceil(len(filters[j])/4) #prune 25% only
    
                retain_filters= filters[j][cut:]
                ele.extend(retain_filters)'''




            #first_ele= ele
    
        
    
        #print('first ele.....',first_ele)
        #print("n_clusters_ =", n_clusters_)
        #print("retained =", len(first_ele))
        return n_clusters_, first_ele


import torch as th
import torch.nn as nn
import numpy as np
import os
import math

class PruningMethod():
    def prune_except_target(self,target_layer_idx,threshold,prunes,folder_name,prune_value,logger):
    
    
        conv_layer = 0
        first_ele = None
        prune_done = False
    
        for layer_name, layer_module in self.named_modules():
    
            if isinstance(layer_module, th.nn.Conv2d) and layer_name != 'conv1':
    
                weight = layer_module.weight.data.cpu().numpy()
    
                # -----------------------------------
                # PRUNE ALL conv1 EXCEPT target
                # -----------------------------------
                if 'conv1' in layer_name:
    
                    # skip target layer
                    if conv_layer == target_layer_idx:
                        print(f"Skipping target layer: {layer_name}")
                        conv_layer += 1
                        continue
    
                    print("="*60)
                    print("PRUNING:", layer_name)
                    print("INDEX:", conv_layer)
                    print("="*60)
    
                    target_bn_name = layer_name.replace('conv1', 'bn1')
    
                    weight_reshape = np.reshape(
                        weight,
                        [weight.shape[0], -1]
                    )

                    prune_count = prune_value[conv_layer]
    
                    _, first_ele = self.cluster_weights_agglo(
                        weight_reshape.T,
                        threshold[conv_layer],
                        prunes,
                        None,
                        conv_layer,
                        prune_count,
                        logger,
                        layer_name=layer_name,
                        first=True
                    )
    
                    first_ele = sorted(first_ele)

                    keep_count = max(1, len(first_ele) - prune_count)
                    first_ele = first_ele[:keep_count]
    
                    print("Original filters:", weight.shape[0])
                    print("Remaining:", len(first_ele))
                    print("Pruned:", weight.shape[0] - len(first_ele))
    
                    # prune conv1 out channels
                    layer_module.weight = nn.Parameter(
                        th.FloatTensor(weight[first_ele]).cuda()
                    )
    
                    layer_module.out_channels = len(first_ele)
    
                    prune_done = True
    
            # -----------------------------------
            # UPDATE NEXT conv2
            # -----------------------------------
                elif prune_done and 'conv2' in layer_name:

                    out_channels = list(
                        range(layer_module.weight.shape[0])
                    )
    
                    layer_module.weight = nn.Parameter(
                        th.FloatTensor(
                            layer_module.weight.data.cpu().numpy()[:, first_ele]
                        ).cuda()
                    )
    
                    layer_module.in_channels = len(first_ele)
                    layer_module.out_channels = len(out_channels)
                    for bn_name, bn_module in self.named_modules():
                        if bn_name == target_bn_name:
                            bn_module.weight = nn.Parameter(
                                bn_module.weight.data[first_ele].clone()
                            )
                            bn_module.bias = nn.Parameter(
                                bn_module.bias.data[first_ele].clone()
                            )
                            bn_module.running_mean = bn_module.running_mean[first_ele].clone()
                            bn_module.running_var = bn_module.running_var[first_ele].clone()
                            bn_module.num_features = len(first_ele)
                            print("Updated BN:", bn_name)
                            break
    
                    print("Updated:", layer_name)
    
                    prune_done = False
                    conv_layer += 1
    
            # -----------------------------------
            # UPDATE BN
            # -----------------------------------
            '''if isinstance(layer_module, nn.BatchNorm2d):
    
                if 'bn1' in layer_name and first_ele is not None:
    
                    layer_module.weight = nn.Parameter(
                        th.FloatTensor(
                            layer_module.weight.data.cpu().numpy()[first_ele]
                        ).cuda()
                    )
    
                    layer_module.bias = nn.Parameter(
                        th.FloatTensor(
                            layer_module.bias.data.cpu().numpy()[first_ele]
                        ).cuda()
                    )

                    layer_module.running_mean = th.from_numpy(
                        layer_module.running_mean.cpu().numpy()[first_ele]
                    ).cuda()
    
                    layer_module.running_var = th.from_numpy(
                        layer_module.running_var.cpu().numpy()[first_ele]
                    ).cuda()
    
                    layer_module.num_features = len(first_ele)
    
                    print("Updated BN:", layer_name)'''
    def prune_single_layer(self,target_layer_idx,threshold,prunes,folder_name,prune_value,logger):
    
        conv_layer = 0
        first_ele = None
        prune_done = False
    
        for layer_name, layer_module in self.named_modules():
    
            if isinstance(layer_module, th.nn.Conv2d) and layer_name != 'conv1':
    
                weight = layer_module.weight.data.cpu().numpy()
    
                # -----------------------------------
                # PRUNE ONLY TARGET conv1
                # -----------------------------------
                if layer_name.find('conv1') != -1:
    
                    if conv_layer != target_layer_idx:
                        conv_layer += 1
                        continue
    
                    print("=" * 60)
                    print("TARGET LAYER :", layer_name)
                    print("TARGET INDEX :", conv_layer)
                    print("=" * 60)
                    target_bn_name = layer_name.replace('conv1', 'bn1')
    
                    path1 = None
    
                    weight_reshape = np.reshape(
                        weight,
                        [weight.shape[0], -1]
                    )
    
                    prune_count = prune_value[conv_layer]

                    n_clusters_, first_ele = self.cluster_weights_agglo(
                        weight_reshape.T,
                        threshold[conv_layer],
                        prunes,
                        path1,
                        conv_layer,
                        prune_count,
                        logger,
                        layer_name=layer_name,
                        first=True
                    )
    
                    first_ele = sorted(first_ele)
                    keep_count = max(1, len(first_ele) - prune_count)
                    first_ele = first_ele[:keep_count]
    
                    print("Original filters :", weight.shape[0])
                    print("Remaining filters:", len(first_ele))
                    print("Pruned filters   :", weight.shape[0] - len(first_ele))
    
                    # prune output filters
                    layer_module.weight = nn.Parameter(
                        th.FloatTensor(
                            weight[first_ele]
                        ).cuda()
                    )
    
                    layer_module.out_channels = len(first_ele)
                    # immediately update matching BN
                    for bn_name, bn_module in self.named_modules():
                    
                        if bn_name == target_bn_name:
                    
                            bn_module.weight = nn.Parameter(
                                th.FloatTensor(
                                    bn_module.weight.data.cpu().numpy()[first_ele]
                                ).cuda()
                            )
                    
                            bn_module.bias = nn.Parameter(
                                th.FloatTensor(
                                    bn_module.bias.data.cpu().numpy()[first_ele]
                                ).cuda()
                            )
    
                    bn_module.running_mean = th.from_numpy(
                        bn_module.running_mean.cpu().numpy()[first_ele]
                    ).cuda()
            
                    bn_module.running_var = th.from_numpy(
                        bn_module.running_var.cpu().numpy()[first_ele]
                    ).cuda()
            
                    bn_module.num_features = len(first_ele)
            
                    print("Updated BN:", bn_name)
                    break
    
                    prune_done = True
                    continue
    
                # -----------------------------------
                # UPDATE ONLY NEXT conv2 INPUT
                # -----------------------------------
                if prune_done and layer_name.find('conv2') != -1:
    
                    out_channels = [
                        i for i in range(layer_module.weight.shape[0])
                    ]
    
                    layer_module.weight = nn.Parameter(
                        th.FloatTensor(
                            layer_module.weight.data.cpu().numpy()[:, first_ele]
                        ).cuda()
                    )
    
                    layer_module.in_channels = len(first_ele)
                    layer_module.out_channels = len(out_channels)

                    print("=" * 60)
                    print("Updated next layer:", layer_name)
                    print("New input channels:", len(first_ele))
                    print("=" * 60)
    
                    break
    
        # -----------------------------------
        # UPDATE MATCHING BN1
        # -----------------------------------
        #conv_layer = 0
    
        for layer_name, layer_module in self.named_modules():
    
            if isinstance(layer_module, nn.BatchNorm2d):
        
                if layer_name == target_bn_name:
    
                    layer_module.weight = nn.Parameter(
                        th.FloatTensor(
                            layer_module.weight.data.cpu().numpy()[first_ele]
                        ).cuda()
                    )
        
                    layer_module.bias = nn.Parameter(
                        th.FloatTensor(
                            layer_module.bias.data.cpu().numpy()[first_ele]
                        ).cuda()
                    )
        
                    layer_module.running_mean = th.from_numpy(
                        layer_module.running_mean.cpu().numpy()[first_ele]
                    ).cuda()
        
                    layer_module.running_var = th.from_numpy(
                        layer_module.running_var.cpu().numpy()[first_ele]
                    ).cuda()
        
                    layer_module.num_features = len(first_ele)
        
                    print("Updated BN:", layer_name)
                    break
    
                        
    
                    conv_layer += 1
        print("Threshold used:", threshold[target_layer_idx])
        print("Selected filters:", first_ele)
        print("Count selected:", len(first_ele))
    
    def prune_filters(self,threshold,prunes,folder_name,prune_value,logger):
      conv_layer=0
      first_ele= None #-------
      print(prunes)
      
      for layer_name, layer_module in self.named_modules():
    
        if(isinstance(layer_module, th.nn.Conv2d)  and layer_name!='conv1'):
            
    
            weight = layer_module.weight.data.cpu().numpy()
    
            if(layer_name.find('conv1')!=-1):
                target_bn_name = layer_name.replace('conv1', 'bn1') #___Prune out-channels____
            #print(layer_name,'.....',conv_layer,'.....', threshold[conv_layer])
            #CREATE PRUNE STEP FOLDER
            path1=None#os.path.join(folder_name+"conv"+str(conv_layer+1)+"/prune"+str(prunes))
            #os.makedirs(path1)
    
            in_channels=[i for i in range(layer_module.weight.shape[1])] 
    
            weight_layers_rearranged_pruned = weight
            #print('2a...',weight_layers_rearranged_pruned.shape)
            weight_layers_rearranged = np.reshape(weight_layers_rearranged_pruned, [weight_layers_rearranged_pruned.shape[0], -1])
            #print('3a.....',weight_layers_rearranged.shape)#converting the filter to the vector
            #Clustering algorithms require vectors. Each filter becomes a feature vector.
            prune_count= prune_value[conv_layer]
            #print('prune_count...',prune_count)
    
            if(prunes>1000):
                '''print("\n")
                print("########################################################")
                print("\n\n")
                print("="*80)
                print("="*80)
                print(f"PROCESSING LAYER : {layer_name}")
                print(f"CONV INDEX       : {conv_layer}")
                print(f"WEIGHT SHAPE     : {weight.shape}")
                print("="*80)
                print("="*80)
                print("Conv Layer Index :", conv_layer)
                print("Original Weight Shape :", weight.shape)
                print("Threshold :", threshold[conv_layer])
                print("########################################################")'''
                n_clusters_,first_ele = self.cluster_weights_agglo(
                    weight_layers_rearranged.T,
                    threshold[conv_layer],
                    prunes,
                    path1,
                    conv_layer,
                    prune_count,
                    logger,
                    layer_name=layer_name,
                    first=True
                ) 
            else:
               #print('calling.....')
               n_clusters_,first_ele = self.cluster_weights_agglo(weight_layers_rearranged.T, threshold[conv_layer],prunes,path1,conv_layer,prune_count, logger,layer_name=layer_name,first=True) #50% pruning
    
            first_ele = sorted(first_ele)
            print("="*50)
            print("="*50)
            print("Layer:", layer_name)
            print("Original filters:", weight.shape[0])
            print("Remaining filters:", len(first_ele))
            print("Pruned filters:", weight.shape[0] - len(first_ele))
            print("="*50)
    
    
    
    
            out_channels= first_ele
            #actual pruning happens here
            
            layer_module.weight = th.nn.Parameter( th.FloatTensor(th.from_numpy(layer_module.weight.data.cpu().numpy()[out_channels])).to('cuda'))
            #keep only required channels
    
    
    
            if(layer_name.find('conv2')!=-1):
                
                
            #___Prune in-channels____
             #print(layer_name,'.....',conv_layer,'.....', threshold[conv_layer])
                in_channels=first_ele
             #weight_layers_rearranged = np.transpose(weight, (1, 0, 2, 3))
             #weight_layers_rearranged_pruned = weight_layers_rearranged[first_ele]
             #weight_layers_rearranged_pruned = np.transpose(weight_layers_rearranged_pruned, (1, 0, 2, 3))
    
            out_channels=[i for i in range(layer_module.weight.shape[0])]
            layer_module.weight = th.nn.Parameter(th.FloatTensor(th.from_numpy(layer_module.weight.data.cpu().numpy()[:,in_channels])).to('cuda'))
            conv_layer+=1
         
            layer_module.in_channels=len(in_channels)
            layer_module.out_channels=len(out_channels)
    
          
          #print(self)
    
    
        if (isinstance(layer_module, th.nn.BatchNorm2d) and layer_name!='bn1' and layer_name.find('bn1')!=-1):
            #print(layer_name,'.....',conv_layer,'.....', threshold[conv_layer])
            out_channels= first_ele

            layer_module.weight=th.nn.Parameter(th.FloatTensor(th.from_numpy(layer_module.weight.data.cpu().numpy()[out_channels])).to('cuda'))
            layer_module.bias=th.nn.Parameter(th.FloatTensor(th.from_numpy(layer_module.bias.data.cpu().numpy()[out_channels])).to('cuda'))
    
            layer_module.running_mean= th.from_numpy(layer_module.running_mean.cpu().numpy()[out_channels]).to('cuda')
            layer_module.running_var=th.from_numpy(layer_module.running_var.cpu().numpy()[out_channels]).to('cuda')
    
    
    
            layer_module.num_features= len(out_channels)
            #print(self)
        if isinstance(layer_module, nn.Linear):
        #fully connected layer
            break

