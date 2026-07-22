%%writefile vgg_network_prune.py

import torch as th
import torch.nn as nn
import torch.nn.init as init
import numpy as np
import logging
import os
import math

from time import localtime, strftime
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans
import scipy.cluster.hierarchy as hac


seed = 1787


class Network():

    def update_best_accuracy(
        self,
        epoch_train_acc,
        epoch_test_acc,
        best_train_acc,
        best_test_acc,
        epoch,
        best_epoch
    ):

        if epoch_test_acc > best_test_acc:
            best_test_acc = epoch_test_acc
            best_train_acc = epoch_train_acc
            best_epoch = epoch

        return best_train_acc, best_test_acc, best_epoch

    def weight_init(self, m):

        if isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d):

            if self.a_type == 'relu':
                init.kaiming_normal_(m.weight.data)

            elif self.a_type == 'leaky_relu':
                init.kaiming_normal_(m.weight.data)

            elif self.a_type in ['tanh', 'sigmoid']:
                g = init.calculate_gain(self.a_type)
                init.xavier_uniform_(m.weight.data, gain=g)

            if m.bias is not None:
                init.constant_(m.bias.data, 0)

    def create_folders(self, total_convs):

        main_dir = strftime(
            "/Results/%b%d_%H:%M:%S%p",
            localtime()
        ) + "_vgg/"

        current_dir = os.getcwd()
        par_dir = os.path.abspath(current_dir + "/../")

        parent_dir = par_dir + main_dir

        os.makedirs(parent_dir, exist_ok=True)

        return parent_dir

    def get_writerow(self, k):

        s = 'wr.writerow(['

        for i in range(k):

            s += 'd[' + str(i) + ']'

            if i < k - 1:
                s += ','
            else:
                s += '])'

        return s

    def get_logger(self, file_path):

        logger = logging.getLogger('gal')

        logger.handlers.clear()

        formatter = logging.Formatter(
            '%(asctime)s | %(message)s',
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

    def cluster_weights_agglo(
        self,
        weight,
        threshold,
        prunes,
        folder_name,
        conv_layer,
        prune_count,
        first=False,
        average=True
    ):

        weight = weight.T
        weight = normalize(weight, norm='l2', axis=1)

        threshold = 1.0 - threshold

        z = hac.linkage(
            weight,
            metric='cosine',
            method='average'
        )

        labels = hac.fcluster(
            z,
            threshold,
            criterion="distance"
        )

        n_clusters_ = len(np.unique(labels))

        kmeans = KMeans(n_clusters=n_clusters_)
        kmeans.fit(weight)

        labels = kmeans.labels_

        selected_filters = []

        for cluster_id in np.unique(labels):

            cluster_idx = np.where(labels == cluster_id)[0]

            l1_vals = [
                np.linalg.norm(weight[idx], 1)
                for idx in cluster_idx
            ]

            best_idx = cluster_idx[np.argmax(l1_vals)]

            selected_filters.append(best_idx)

        return n_clusters_, selected_filters