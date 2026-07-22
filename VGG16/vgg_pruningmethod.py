import torch as th
import torch.nn as nn
import numpy as np
import os
import math

filters_selected = []
no_of_dimensions = -1


class PruningMethod():
    
    def prune_single_layer(self,target_layer_idx,threshold,prunes,folder_name,prune_percentage):
        
        conv_layers = []
        bn_layers = []
    
        # collect all conv and bn layers
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                conv_layers.append(m)
    
            if isinstance(m, nn.BatchNorm2d):
                bn_layers.append(m)
    
        target_layer = conv_layers[target_layer_idx]
    
        # -----------------------------
        # Step 1: get weights
        # -----------------------------
        weight = target_layer.weight.data.cpu().numpy()
        bias = target_layer.bias.data.cpu().numpy()
    
        weight_reshape = weight.reshape(weight.shape[0], -1)

        prune_count = math.ceil(
            weight_reshape.shape[0] * prune_percentage[target_layer_idx]
        )
    
        # -----------------------------
        # Step 2: select filters
        # -----------------------------
        _, selected_idx = self.cluster_weights_agglo(
            weight_reshape.T,
            threshold,
            prunes,
            folder_name,
            target_layer_idx,
            prune_count,
            first=True
        )

        selected_idx = sorted(list(set(selected_idx)))
    
        # -----------------------------
        # Step 3: prune current conv
        # -----------------------------
        pruned_weight = weight[selected_idx]
        pruned_bias = bias[selected_idx]
    
        target_layer.out_channels = len(selected_idx)
    
        target_layer.weight = nn.Parameter(
            th.from_numpy(pruned_weight)
        )
    
        target_layer.bias = nn.Parameter(
            th.from_numpy(pruned_bias)
        )

        # -----------------------------
        # Step 4: prune BatchNorm
        # -----------------------------
        target_bn = bn_layers[target_layer_idx]
    
        target_bn.weight = nn.Parameter(
            target_bn.weight.data[selected_idx]
        )
    
        target_bn.bias = nn.Parameter(
            target_bn.bias.data[selected_idx]
        )
    
        target_bn.running_mean = target_bn.running_mean[selected_idx]
        target_bn.running_var = target_bn.running_var[selected_idx]
    
        target_bn.num_features = len(selected_idx)
    
        target_bn._buffers['running_mean'] = target_bn.running_mean
        target_bn._buffers['running_var'] = target_bn.running_var

    # -----------------------------
    # Step 5: update next conv input
    # -----------------------------
        if target_layer_idx < len(conv_layers) - 1:
    
            next_layer = conv_layers[target_layer_idx + 1]
    
            next_weight = next_layer.weight.data.cpu().numpy()
    
            next_weight = next_weight[:, selected_idx, :, :]
    
            next_layer.in_channels = len(selected_idx)
    
            next_layer.weight = nn.Parameter(
                th.from_numpy(next_weight)
            )

    # -----------------------------
    # Step 6: if last conv update FC
    # -----------------------------
        else:
            fc_layer = self.fc1[0]
    
            fc_weight = fc_layer.weight.data.cpu().numpy()
    
            fc_weight = fc_weight[:, selected_idx]
    
            fc_layer.in_features = len(selected_idx)
    
            fc_layer.weight = nn.Parameter(
                th.from_numpy(fc_weight)
            )
    
        print(f"Pruned Conv Layer {target_layer_idx}")
        print(f"Remaining filters: {len(selected_idx)}")

    def prune_filters(self, threshold, prunes, folder_name, prune_percentage):
        conv_layer = 0
        total = None
        first_ele = None

        print(prunes)

        for layer_name, layer in self.named_modules():

            if isinstance(layer, nn.Conv2d):
                if conv_layer > 1:
                    continue

                

                weight = layer.weight.data.cpu().numpy()
                bias = layer.bias.data.cpu().numpy()
                # update second conv input channels
                
                

                if first_ele is not None:
                    
                    
                    valid_idx = [i for i in first_ele if i < weight.shape[1]]
                    weight = weight[:, valid_idx, :, :]

                weight_layers_rearranged_pruned = weight

                weight_layers_rearranged = np.reshape(
                    weight_layers_rearranged_pruned,
                    [weight_layers_rearranged_pruned.shape[0], -1]
                )

                prune_count = math.ceil(
                    weight_layers_rearranged.shape[0] *
                    prune_percentage[conv_layer]
                )

                # CREATE PRUNE STEP FOLDER
                path1 = None

                

                #if first_ele is not None:
                    #weight = weight[:, first_ele, :, :]

                weight_layers_rearranged_pruned = weight

                weight_layers_rearranged = np.reshape(
                    weight_layers_rearranged_pruned,
                    [weight_layers_rearranged_pruned.shape[0], -1]
                )

                prune_count = math.ceil(
                    weight_layers_rearranged.shape[0] *
                    prune_percentage[conv_layer]
                )

                if prunes > 1000:

                    n_clusters_, first_ele = self.cluster_weights_agglo(
                        weight_layers_rearranged.T,
                        threshold,
                        prunes,
                        path1,
                        conv_layer,
                        prune_count,
                        first=True
                    )

                else:

                    n_clusters_, first_ele = self.cluster_weights_agglo(
                        weight_layers_rearranged.T,
                        threshold,
                        prunes,
                        path1,
                        conv_layer,
                        prune_count,
                        first=True
                    )

                conv_layer += 1

                first_ele = sorted(list(set(first_ele)))

                weight_pruned = weight_layers_rearranged[first_ele]
                bias_pruned = bias[first_ele]

                weight_pruned = np.reshape(
                    weight_pruned,
                    [
                        len(first_ele),
                        weight_layers_rearranged_pruned.shape[1],
                        weight_layers_rearranged_pruned.shape[2],
                        weight_layers_rearranged_pruned.shape[3]
                    ]
                )

                params_1 = np.shape(weight_pruned)

                layer.out_channels = params_1[0]
                layer.in_channels = params_1[1]

                weight_tensor = th.from_numpy(weight_pruned)
                bias_tensor = th.from_numpy(bias_pruned)

                layer.weight = th.nn.Parameter(weight_tensor)
                layer.bias = th.nn.Parameter(bias_tensor)
                conv_layers = [m for m in self.modules() if isinstance(m, nn.Conv2d)]

                if conv_layer < len(conv_layers):
                    next_weight = next_layer.weight.data.cpu().numpy()

                    valid_idx = [i for i in first_ele if i < next_weight.shape[1]]
                    
                    next_weight = next_weight[:, valid_idx, :, :]
                    
                    next_layer.in_channels = len(valid_idx)
                    
                    next_layer.weight = th.nn.Parameter(
                        th.from_numpy(next_weight)
                    )

            if isinstance(layer, nn.BatchNorm2d) and first_ele is not None:
                
                
                
                bnorm_weight = layer.weight.data.cpu().numpy()
                bnorm_weight = bnorm_weight[first_ele]
            
                bnorm_bias = layer.bias.data.cpu().numpy()
                bnorm_bias = bnorm_bias[first_ele]
            
                bnorm_rm = layer.running_mean.cpu().numpy()
                bnorm_rm = bnorm_rm[first_ele]
            
                bnorm_rv = layer.running_var.cpu().numpy()
                bnorm_rv = bnorm_rv[first_ele]
            
                # update params
                layer.num_features = len(first_ele)
            
                layer.weight = th.nn.Parameter(
                    th.from_numpy(bnorm_weight)
                )

                layer.bias = th.nn.Parameter(
                    th.from_numpy(bnorm_bias)
                )
            
                # VERY IMPORTANT
                layer.running_mean = th.from_numpy(bnorm_rm)
                layer.running_var = th.from_numpy(bnorm_rv)
            
                # update internal buffers
                layer._buffers['running_mean'] = layer.running_mean
                layer._buffers['running_var'] = layer.running_var

                

            if isinstance(layer, nn.Linear):

                weight_linear = layer.weight.data.cpu().numpy()

                weight_linear_rearranged = np.transpose(weight_linear, (1, 0))

                weight_linear_rearranged_pruned = weight_linear_rearranged[first_ele]

                weight_linear_rearranged_pruned = np.transpose(
                    weight_linear_rearranged_pruned,
                    (1, 0)
                )

                layer.in_features = int(
                    np.shape(weight_linear_rearranged_pruned)[1]
                )

                linear_tensor = th.from_numpy(weight_linear_rearranged_pruned)

                layer.weight = th.nn.Parameter(linear_tensor)

                break

    def get_indices_topk(self, layer_bounds, i, prune_limit, prune_percentage):

        indices = int(len(layer_bounds) * prune_percentage[i]) + 1
        p = len(layer_bounds)

        if (p - indices) < prune_limit:
            remaining = p - prune_limit
            indices = remaining

        k = sorted(
            range(len(layer_bounds)),
            key=lambda j: layer_bounds[j]
        )[:indices]

        return k

    def get_indices_bottomk(self, layer_bounds, i, prune_limit):

        k = sorted(
            range(len(layer_bounds)),
            key=lambda j: layer_bounds[j]
        )[-prune_limit:]

        return k

      
#vgg_network_prune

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
import math
from sklearn.cluster import KMeans

seed = 1787


class Network():
    def update_best_accuracy(self,epoch_train_acc,epoch_test_acc,best_train_acc,best_test_acc,epoch,best_epoch):

        if epoch_test_acc > best_test_acc:
            best_test_acc = epoch_test_acc
            best_train_acc = epoch_train_acc
            best_epoch = epoch
    
        return best_train_acc, best_test_acc, best_epoch

    def weight_init(self, m):
        if isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d):
            if self.a_type == 'relu':
                init.kaiming_normal_(m.weight.data, nonlinearity=self.a_type)
                init.constant_(m.bias.data, 0)
            elif self.a_type == 'leaky_relu':
                init.kaiming_normal_(m.weight.data, nonlinearity=self.a_type)
                init.constant_(m.bias.data, 0)
            elif self.a_type == 'tanh':
                g = init.calculate_gain(self.a_type)
                init.xavier_uniform_(m.weight.data, gain=g)
                init.constant_(m.bias.data, 0)
            elif self.a_type == 'sigmoid':
                g = init.calculate_gain(self.a_type)
                init.xavier_uniform_(m.weight.data, gain=g)
                init.constant_(m.bias.data, 0)
            else:
                raise
                return NotImplemented

    
    def create_folders(self,total_convs):

      main_dir=strftime("/Results/%b%d_%H:%M:%S%p", localtime() )+"_vgg/"
      import os
      current_dir = os.getcwd()
      par_dir = os.path.abspath(current_dir + "/../")
      parent_dir=par_dir+main_dir
      '''for i in range(total_convs):
        path1=os.path.join(parent_dir, "conv"+str(i+1))
        os.makedirs(path1)'''
      os.makedirs(parent_dir)
      return parent_dir


    def get_writerow(self,k):

      s='wr.writerow(['
      for i in range(k):
          s=s+'d['+str(i)+']'
          if(i<k-1):
             s=s+','
          else:
             s=s+'])'
      return s


    import logging

    def get_logger(self, file_path):
    
        logger = logging.getLogger('gal')
    
        # Remove ALL existing handlers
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
    
        logger.setLevel(logging.INFO)
        logger.propagate = False
    
        return logger
    

    def cluster_weights_agglo(self,weight, threshold,prunes,folder_name,conv_layer,prune_count, first=False, average=True):

        rem= prune_count
        #t0 = time.time()
        #print(type(weight))
        print('1...',weight.shape)
        weight = weight.T
        #print('1...',weight.shape, type(weight))
        weight = normalize(weight, norm='l2', axis=1)
        #print('2...',weight.shape)
        threshold =  1.0-threshold   # Conversion to distance measure
        #clusters = hcluster.fclusterdata(weight, threshold, criterion="distance", metric='cosine', depth=1, method='centroid')
        #z = hac.linkage(weight, metric='cosine', method='complete')
        z = hac.linkage(weight, metric='cosine', method='average')
        

        #print('z.......',len(z))
        labels = hac.fcluster(z, threshold, criterion="distance")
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


        # Define the number of clusters
        num_clusters = n_clusters_
        # Perform KMeans clustering
        kmeans = KMeans(n_clusters=num_clusters)
        kmeans.fit(weight)
        # Get cluster assignments for each data point
        cluster_assignments = kmeans.labels_
        #print(cluster_assignments, len(cluster_assignments),len(np.unique(cluster_assignments)))
        #print('a_sorted...',len(a_sorted1), a_sorted1, type(a_sorted1))
        #import sys
        #sys.exit()
        labels=cluster_assignments

        a = np.array(labels)
        sort_idx = np.argsort(a)
        a_sorted1 = a[sort_idx]





        if(first==False): # retain ONLY 1 from each cluster one shot

            unq_first = np.concatenate(([True], a_sorted1[1:] != a_sorted1[:-1]))
            #print('unq_first...',len(unq_first), unq_first)

            unq_items = a_sorted1[unq_first]
            unq_count = np.diff(np.nonzero(unq_first)[0])
            unq_idx = np.split(sort_idx, np.cumsum(unq_count))
            first_ele = [unq_idx[idx][-1] for idx in range(len(unq_idx))]
        else: # retain % of filters from each cluster
            '''highest=[]
            a_sorted= np.sort(labels)
            val2= sort_idx
            temp=[] 
            filters=[]      
            #_______For getting each cluster as a sublist__________________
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
                 temp.append(norm(weight[f],2)) #L1-norm#chaneddddddddddddddddddddddd
               l1_norms.append(np.around(temp,3))  

            sorted_filters=[]
            for i in range(len(filters)):
                 sorted_filters.append( [x for _,x in sorted(zip(l1_norms[i],filters[i]))])
                 #print('l1_norms[i].....',l1_norms[i],'...filters[i]..',filters[i],'....sorted_filters[i].....',sorted_filters[i],'...max..',[max(l1_norms[i])])#______l1_norms is not sorted and filters is sorted____________

                 highest.extend([max(l1_norms[i])]) #____CONDITION FOR SELCTING WITHIN EACH CLUSTER___

            #______________plot histogram______
            for i in range(len(l1_norms)):
                 plt.hist(l1_norms[i], weights=np.ones(len(l1_norms[i])) / len(l1_norms[i]))
                 plt.gca().yaxis.set_major_formatter(PercentFormatter(1))
                 plt.savefig(folder_name+"/c"+str(i+1)+".png")
                 plt.clf()
                 plt.cla()
                 plt.close()


            #_________SORTING AMONG CLUSTERS_____________
            cluster_imp_sorted_filters=[]
            cluster_imp_sorted_filters.extend( [x for _,x in sorted(zip(highest,sorted_filters))] )#___filters in each cluser sorted based on l1 norm___
            #cluster_imp_sorted_filters.extend( [x for _,x in sorted(zip(highest,filters))] ) #___filters in each cluser are random___

            #__________for printing__________________
            print('+++++++++++')
            for i in range(len(cluster_imp_sorted_filters)):
                 juju=[]
                 for k in cluster_imp_sorted_filters[i]:
                     juju.append(norm(weight[k],1))
                 print('set...', cluster_imp_sorted_filters[i],'...highest...',max(juju),'...l1_calc...',juju)
                 #__________END PRinting____________________

            filters= cluster_imp_sorted_filters#[0] #Methods 1,2,3,4
            #filters=sorted_filters #Method_original_l1_norm
            #filters= filters #Method_original_random

            ele=[]
            flattened_filters = [item for sublist in filters for item in sublist]

            #_____Method1______
            #ele= flattened_filters[math.ceil(rem):]
            

            #________Method2____
            retain_indexes=[]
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
                ele.extend(retain_filters)

            #_______original_random_______
            for j in range(len(filters)):

                if(len(filters[j])==1):
                  cut=0
                else:
                  cut= math.ceil(len(filters[j])/4) #prune 25% only

                retain_filters= filters[j][cut:]
                ele.extend(retain_filters)  
                retain_filters= filters[j][-1]
                ele.append(retain_filters)




            first_ele= ele'''
            # ---------------------------------------------------
            # CREATE CLUSTERS
            # ---------------------------------------------------
            
            a_sorted = np.sort(labels)
            
            val2 = sort_idx
            
            temp = []
            
            filters = []
            
            for i in range(len(a_sorted)):
            
                val = a_sorted[i]
            
                if i == len(a_sorted) - 1:
            
                    temp.append(val2[i])
            
                    filters.append(temp)
            
                    temp = []
            
                elif val != a_sorted[i + 1]:
            
                    temp.append(val2[i])
            
                    filters.append(temp)
            
                    temp = []
            
                else:
            
                    temp.append(val2[i])
            
            #print("Clusters :", filters)
                      # ---------------------------------------------------
            # SORT FILTERS INSIDE EACH CLUSTER
            # USING L1 NORM
            # ---------------------------------------------------
            
            cluster_sorted = []
            
            cluster_scores = []

            for cluster in filters:
            
                norm_list = []
            
                for f in cluster:
            
                    l1 = np.linalg.norm(weight[f], 1)

                    norm_list.append((f, l1))
        
                    # descending order
                norm_list = sorted(
                    norm_list,
                    key=lambda x: x[1],
                    reverse=True
                )
            
                sorted_filters = [x[0] for x in norm_list]
            
                cluster_sorted.append(sorted_filters)
            
                cluster_scores.append(norm_list[0][1])
            
            #print("Sorted filters :", cluster_sorted)
            # ---------------------------------------------------
            # SORT CLUSTERS
            # USING HIGHEST L1 FILTER
            # ---------------------------------------------------
            
            cluster_sorted = [
            
                x for _, x in sorted(
            
                    zip(cluster_scores, cluster_sorted),
            
                    key=lambda z: z[0],
            
                    reverse=True
                )
            ]
            
            #print("Cluster importance sorted :", cluster_sorted)
            # ---------------------------------------------------
            # INITIALIZE F
            # ---------------------------------------------------
            
            selected_filters = []
            
            first_cluster = cluster_sorted[0]
            
            best_filter = first_cluster[0]
            
            selected_filters.append(best_filter)
            
            #print("Initial selected filter :", best_filter)
            # ---------------------------------------------------
            # ITERATIVE REPRESENTATIVE SELECTION
            # ---------------------------------------------------
            
            for idx in range(1, len(cluster_sorted)):
            
                current_cluster = cluster_sorted[idx]
            
                #print("\nProcessing Cluster :", current_cluster)
            
                # ------------------------------------------------
                # F matrix
                # already selected filters
                # ------------------------------------------------

                F = weight[selected_filters]
            
                # ------------------------------------------------
                # G matrix
                # current cluster filters
                # ------------------------------------------------
            
                G = weight[current_cluster]
            
                #print("F shape :", F.shape)
            
                #print("G shape :", G.shape)
            
                # ------------------------------------------------
                # normalize
                # ------------------------------------------------
            
                F_norm = normalize(F, axis=1)

                G_norm = normalize(G, axis=1)
            
                # ------------------------------------------------
                # cosine similarity matrix
                # V = F^T G
                # ------------------------------------------------
            
                V = np.matmul(F_norm, G_norm.T)
            
                #print("V shape :", V.shape)

                # ------------------------------------------------
                # absolute values
                # ------------------------------------------------
            
                V_abs = np.abs(V)
            
                # ------------------------------------------------
                # column-wise max
                # argmax(|vi|)
                # ------------------------------------------------
            
                col_max = np.max(V_abs, axis=0)
            
                #print("Column max :", col_max)
            
                # ------------------------------------------------
                # row-wise minimum redundancy
                # argmin(|vi|)
                # ------------------------------------------------
            
                best_idx = np.argmin(col_max)
            
                #print("Selected index :", best_idx)
            
                chosen_filter = current_cluster[best_idx]
            
                #print("Chosen filter :", chosen_filter)

                # ------------------------------------------------
                # append to selected filters
                # ------------------------------------------------
            
                selected_filters.append(chosen_filter)
            
                #print("Updated selected filters :", selected_filters)
             
                # FINAL FILTERS
                first_ele = selected_filters
                
                #print("\nFinal retained filters :", first_ele)

                    

        

        #print('first ele.....',first_ele)
        return n_clusters_, first_ele
