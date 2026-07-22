import numpy as np
import torch
import torch.nn as nn
import math

class PruningMethod():
    
    def get_first_conv(self,module):
        for layer in module.modules():
            if isinstance(layer, nn.Conv2d):
                return layer
        return None
    
    def get_keep_filters(self,conv_layer,threshold,prunes,conv_id,logger,prune_percentage=0.05):
    
        weight = conv_layer.weight.data.cpu().numpy()
    
        weight_flat = weight.reshape(
            weight.shape[0],
            -1
        ) #flattens each filter
    
        prune_count = math.ceil(
            weight.shape[0] * prune_percentage
        )
    
        _, selected = self.cluster_weights_agglo(
            weight_flat.T,
            threshold,
            prunes,
            None,
            conv_id,
            prune_count,
            logger
        )
    
        selected = list(set(selected))
        
        required_keep = weight.shape[0] - prune_count
        
        # if clustering gives more filters than needed
        if len(selected) >= required_keep:
            keep_filters = selected[:required_keep]
    
        # if clustering gives fewer filters than needed
        else:
            remaining = list(
                set(range(weight.shape[0])) - set(selected)
        )
    
            need = required_keep - len(selected)
        
            keep_filters = selected + remaining[:need]
    
        return keep_filters
        # ==================================================
        
    
    def prune_output_filters(
            self,
            conv_layer,
            keep_filters):
    
        weight = conv_layer.weight.data
    
        
        new_weight = weight[
            keep_filters,
            :,
            :,
            :
        ]#selects only surviving filters
        
    
        conv_layer.weight = nn.Parameter(
            new_weight.clone()
        )
    
        # --------------------
        # prune bias also
        # --------------------
        if conv_layer.bias is not None:

            new_bias = conv_layer.bias.data[keep_filters]
            
    
            conv_layer.bias = nn.Parameter(
                new_bias.clone()
            )
    
        conv_layer.out_channels = len(
            keep_filters
        )
    
        return conv_layer

    # ==================================================
    # PRUNE INPUT CHANNELS
    # ==================================================
    
    def prune_input_channels(
            self,
            conv_layer,
            kept_channels):

        weight = conv_layer.weight.data

        valid_channels = [
            c for c in kept_channels
            if c < weight.shape[1]
        ]
        
        new_weight = weight[
            :,
            valid_channels,
            :,
            :
        ]# removes the unnused input channels here the weights are rearranged

        conv_layer.weight = nn.Parameter(
            new_weight.clone()
        )

        conv_layer.in_channels = len(
            valid_channels
        )

        return conv_layer

    # ==================================================
    # PRUNE BATCHNORM
    # ==================================================
    
    def prune_batchnorm(
            self,
            bn_layer,
            keep_filters):

        bn_layer.weight = nn.Parameter(
            bn_layer.weight.data[
                keep_filters
            ].clone() #keeps only surviving channels
        )

        bn_layer.bias = nn.Parameter(
            bn_layer.bias.data[
                keep_filters
            ].clone()
        )

        bn_layer.running_mean = (
            bn_layer.running_mean[
                keep_filters
            ].clone()
        )

        bn_layer.running_var = (
            bn_layer.running_var[
                keep_filters
            ].clone()
        )

        bn_layer.num_features = len(
            keep_filters
        )

        return bn_layer

    # ==================================================
    # BUILD CONCAT CHANNEL LIST
    # ==================================================
    #layout of channels after concatenation
    
    def build_kept_channels_new(
        self,
        keep1,
        keep2_second,
        keep3_second,
        keep4,
        orig1,
        orig2_second,
        orig3_second,
        orig4):

        kept_channels = []
    
        # Branch1
        kept_channels.extend(
            keep1
        )
    
        # Branch2 offset
        offset = orig1
    
        kept_channels.extend(
            [offset + x for x in keep2_second]
        )
    
        # Branch3 offset
        offset = (
            orig1
            + orig2_second
        )
    
        kept_channels.extend(
            [offset + x for x in keep3_second]
        )
    
        # Branch4 offset
        offset = (
            orig1
            + orig2_second
            + orig3_second
        )
    
        kept_channels.extend(
            [offset + x for x in keep4]
        )

        return kept_channels
        # ==================================================
        # PRINT LAYER REDUCTION
    
        # ==================================================
    
    def print_layer_reduction(
        self,
        layer_name,
        original_filters,
        remaining_filters):

        pruned = original_filters - remaining_filters
    
        reduction = (
            pruned / original_filters
        ) * 100
    
        print(
            f"{layer_name:<28} "
            f"Filters {original_filters:>4}"
            f" -> {remaining_filters:>4}"
            f" (Pruned: {pruned:>4})"
        )

        print(
            f"{reduction:.2f}% |"
        )
        # ==================================================
        # PRUNE ALL INCEPTION BLOCKS
        # ==================================================
    
    def prune_except_target(self,target_block_name,threshold,prunes,logger=None):
        

        BLOCKS = [
            ("inception_a3", self.inception_a3),
            ("inception_b3", self.inception_b3),
            ("inception_a4", self.inception_a4),
            ("inception_b4", self.inception_b4),
            ("inception_c4", self.inception_c4),
            ("inception_d4", self.inception_d4),
            ("inception_e4", self.inception_e4),
            ("inception_a5", self.inception_a5),
            ("inception_b5", self.inception_b5)
        ]

        print("\n===================================")
        print("PRUNING ALL BLOCKS EXCEPT TARGET")
        print("===================================")
    
        for i in range(len(BLOCKS)):

            block_name, current_block = BLOCKS[i]
    
            # -----------------------------
            # SKIP TARGET BLOCK
            # -----------------------------
            if block_name == target_block_name:
    
                print(f"\nSkipping Target Block : {block_name}")
    
                # get output channels of skipped block
                kept_channels = list(range(
                    current_block.branch1x1[0].out_channels +
                    current_block.branch3x3[3].out_channels +
                    current_block.branch5x5[3].out_channels +
                    current_block.branch_pool[1].out_channels
                ))

                # adjust next block inputs
                if i + 1 < len(BLOCKS):
    
                    next_block = BLOCKS[i + 1][1]
    
                    self.prune_input_channels(
                        next_block.branch1x1[0],
                        kept_channels
                    )
    
                    self.prune_input_channels(
                        next_block.branch3x3[0],
                        kept_channels
                    )
    
                    self.prune_input_channels(
                        next_block.branch5x5[0],
                        kept_channels
                    )
    
                    self.prune_input_channels(
                        next_block.branch_pool[1],
                        kept_channels
                    )
    
                continue
    
            # -----------------------------
            # PRUNE ALL OTHER BLOCKS
            # -----------------------------
            print(f"\nPruning Block : {block_name}")
    
            next_block = None
            if i + 1 < len(BLOCKS):
                next_block = BLOCKS[i + 1][1]
    
            self.prune_inception_block(
                block_name=block_name,
                current_block=current_block,
                next_block=next_block,
                threshold=threshold,
                prunes=prunes,
                prune_value=1,
                logger=logger
            )
    
        print("\n===================================")
        print("PRUNING COMPLETED")
        print("===================================")
    def prune_filters(
            self,
            threshold,
            prunes,
            folder_name=None,
            prune_percentage=None,
            logger=None):

        BLOCKS = [
    
                ("inception_a3",
                 self.inception_a3,
                 self.inception_b3),
            
                ("inception_b3",
                 self.inception_b3,
                 self.inception_a4),
            
                ("inception_a4",
                 self.inception_a4,
                 self.inception_b4),
            
                ("inception_b4",
                 self.inception_b4,
                 self.inception_c4),
            
                ("inception_c4",
                 self.inception_c4,
                 self.inception_d4),
        
                ("inception_d4",
                 self.inception_d4,
                 self.inception_e4),
            
                ("inception_e4",
                 self.inception_e4,
                 self.inception_a5),
            
                ("inception_a5",
                 self.inception_a5,
                 self.inception_b5)
        ]
        print("\n===================================")
        print("GOOGLENET PRUNING STARTED")
        print("===================================")
        print("\n===== LAYER-WISE REDUCTION =====\n")
        for block_name, current_block, next_block in BLOCKS:

            print(
                "\nPruning Block :",
                block_name
            )

            self.prune_inception_block(
                
                block_name=block_name,

                current_block=current_block,

                next_block=next_block,

                threshold=threshold,

                prunes=prunes,

                prune_value=1,

                logger=logger
            )

        print("\n===================================")
        print("GOOGLENET PRUNING COMPLETED")
        print("===================================")
    # ==================================================
    # PRUNE ONE INCEPTION BLOCK
    # ==================================================
    def prune_inception_block(
            self,
            block_name,
            current_block,
            next_block,
            threshold,
            prunes,
            prune_value,
            logger=None):

        # ------------------------------------------
        # ORIGINAL FILTER COUNTS
        # ------------------------------------------

        orig1 = current_block.branch1x1[0].weight.shape[0]

        orig2 = current_block.branch3x3[0].weight.shape[0]
        orig2_second = current_block.branch3x3[3].weight.shape[0]
        
        orig3 = current_block.branch5x5[0].weight.shape[0]
        orig3_second = current_block.branch5x5[3].weight.shape[0]
        orig3_third = current_block.branch5x5[6].weight.shape[0]
        
        orig4 = current_block.branch_pool[1].weight.shape[0]
        # ------------------------------------------
        # BRANCH 1
        # ------------------------------------------

        # weight = current_block.branch1.conv.weight.data.cpu().numpy()

        # weight_flat = weight.reshape(
        #     weight.shape[0],
        #     -1
        # )

        # _, keep1 = self.cluster_weights_agglo(
        #     weight_flat.T,
        #     threshold,
        #     prunes,
        #     None,
        #     0,
        #     prune_value,
        #     logger
        # )

        # keep1 = list(keep1)
        keep1 = self.get_keep_filters(
            current_block.branch1x1[0],
            threshold,
            prunes,
            0,
            logger,
            prune_percentage=0.40
        )            

        # ------------------------------------------
        # BRANCH 2
        # ------------------------------------------

        # weight = current_block.branch2[0].conv.weight.data.cpu().numpy()
        # weight_flat = weight.reshape(
        #     weight.shape[0],
        #     -1
        # )

        # _, keep2 = self.cluster_weights_agglo(
        #     weight_flat.T,
        #     threshold,
        #     prunes,
        #     None,
        #     1,
        #     prune_value,
        #     logger
        # )

        # keep2 = list(keep2)
        keep2 = self.get_keep_filters(
            current_block.branch3x3[0],
            threshold,
            prunes,
            1,
            logger,
            prune_percentage=0.40
        )

       
        # ------------------------------------------
        # BRANCH 3
        # ------------------------------------------

        # weight = current_block.branch3[0].conv.weight.data.cpu().numpy()
        # weight_flat = weight.reshape(
        #     weight.shape[0],
        #     -1
        # )
        # _, keep3 = self.cluster_weights_agglo(
        #     weight_flat.T,
        #     threshold,
        #     prunes,
        #     None,
        #     2,
        #     prune_value,
        #     logger
        # )

                # keep3 = list(keep3)
        keep3 = self.get_keep_filters(
            current_block.branch5x5[0],
            threshold,
            prunes,
            2,
            logger,
            prune_percentage=0.40
        )
        # ------------------------------------------
        # BRANCH 4
        # ------------------------------------------

        # weight = current_block.branch4[1].conv.weight.data.cpu().numpy()

        # weight_flat = weight.reshape(
        #     weight.shape[0],
        #     -1
        # )

        # _, keep4 = self.cluster_weights_agglo(weight_flat.T,threshold,prunes,None,3,prune_value,logger)

        # keep4 = list(keep4)
        keep4 = self.get_keep_filters(
            current_block.branch_pool[1],
            threshold,
            prunes,
            3,
            logger,
            prune_percentage=0.40
        )

        # ------------------------------------------
        # SAFETY CHECK
        # ------------------------------------------

        if len(keep1) == 0:
            keep1 = [0]

        if len(keep2) == 0:
            keep2 = [0]

        if len(keep3) == 0:
            keep3 = [0]

        if len(keep4) == 0:
            keep4 = [0]
        keep1 = list(keep1)
        keep2 = list(keep2)
        keep3 = list(keep3)
        keep4 = list(keep4)
        # ------------------------------------------
        # PRUNE FIRST-STAGE OUTPUT FILTERS
        # ------------------------------------------

        self.prune_output_filters(
            current_block.branch1x1[0],
            keep1
        )
        
        self.prune_output_filters(
            current_block.branch3x3[0],
            keep2
        )
        
        self.prune_output_filters(
            current_block.branch5x5[0],
            keep3
        )
        
        self.prune_output_filters(
            current_block.branch_pool[1],
            keep4
        )

        # ------------------------------------------
        # UPDATE SECOND CONV INPUT CHANNELS
        # ------------------------------------------
        
        self.prune_input_channels(
            current_block.branch3x3[3],
            keep2
        )
        
        self.prune_input_channels(
            current_block.branch5x5[3],
            keep3
        )
        kept_channels = keep1 + keep2 + keep3 + keep4

        # OUTPUT FILTER PRUNING
        # ------------------------------------------

        '''if next_block is not None:
            
            

            self.prune_input_channels(
                next_block.branch1x1[0],
                kept_channels
            )
        
            self.prune_input_channels(
                next_block.branch2[0].conv,
                kept_channels
            )
        
            self.prune_input_channels(
                next_block.branch3[0].conv,
                kept_channels
            )
        
            self.prune_input_channels(
                next_block.branch4[1].conv,
                kept_channels
            )
        
            print("Next block inputs updated")
        
        else:
            print("Last block reached. No next block to update.")'''

     
        
        # ------------------------------------------
        # UPDATE BRANCH2 SECOND CONV INPUTS
        # ------------------------------------------
        
        
        # weight = current_block.branch2[1].conv.weight.data.cpu().numpy()
        
        # weight_flat = weight.reshape(
        #     weight.shape[0],
        #     -1
        # )

        # _, keep2_second = self.cluster_weights_agglo(
        #     weight_flat.T,
        #     threshold,
        #     prunes,
        #     None,
        #     10,
        #     prune_value,
        #     logger
        # )
        
        # keep2_second = list(keep2_second)
        keep2_second = self.get_keep_filters(
            current_block.branch3x3[3],
            threshold,
            prunes,
            10,
            logger,
            prune_percentage=0.40
        )
        
        if len(keep2_second) == 0:
            keep2_second = [0]
        
        self.prune_output_filters(
            current_block.branch3x3[3],
            keep2_second
        )
        
        self.prune_batchnorm(
            current_block.branch3x3[4],
            keep2_second
        )
        print(
            f"{block_name} second stage:"
        )
        
        print(
            "branch2.1",
            orig2_second,
            "->",
            len(keep2_second)
        )
        
        # ------------------------------------------
        # BRANCH3 SECOND CONV PRUNING
        # ------------------------------------------

        # weight = current_block.branch3[1].conv.weight.data.cpu().numpy()
        
        # weight_flat = weight.reshape(
        #     weight.shape[0],
        #     -1
        # )

        # _, keep3_second = self.cluster_weights_agglo(
        #     weight_flat.T,
        #     threshold,
        #     prunes,
        #     None,
        #     11,
        #     prune_value,
        #     logger
        # )
        
        # keep3_second = list(keep3_second)

        keep3_second = self.get_keep_filters(
            current_block.branch5x5[3],
            threshold,
            prunes,
            11,
            logger,
            prune_percentage=0.40
        )        
        if len(keep3_second) == 0:
            keep3_second = [0]
        
        self.prune_output_filters(
            current_block.branch5x5[3],
            keep3_second
        )
        
        self.prune_batchnorm(
            current_block.branch5x5[4],
            keep3_second
        )
        self.prune_input_channels(
            current_block.branch5x5[6],
            keep3_second
        )
        keep3_third = self.get_keep_filters(
            current_block.branch5x5[6],
            threshold,
            prunes,
            12,
            logger,
            prune_percentage=0.40
        )
        
        self.prune_output_filters(
            current_block.branch5x5[6],
            keep3_third
        )
        
        self.prune_batchnorm(
            current_block.branch5x5[7],
            keep3_third
        )
        print(
            "branch3.1",
            orig3_second,
            "->",
            len(keep3_second)
        )
        # ------------------------------------------
        # BATCHNORM PRUNING
        # ------------------------------------------

        self.prune_batchnorm(current_block.branch1x1[1], keep1)

        self.prune_batchnorm(current_block.branch3x3[1], keep2)

        self.prune_batchnorm(current_block.branch5x5[1], keep3)

        self.prune_batchnorm(current_block.branch_pool[2], keep4)
        
       
        # ------------------------------------------
        # BUILD CONCAT CHANNELS
        # ------------------------------------------
      
        kept_channels = self.build_kept_channels_new(

            keep1=keep1,
        
            keep2_second=keep2_second,
        
            keep3_second=keep3_third,
        
            keep4=keep4,
        
            orig1=orig1,
        
            orig2_second=orig2_second,
        
            orig3_second=orig3_second,
        
            orig4=orig4
        )
        print(
            "kept_channels:",
            len(kept_channels)
        )
        
        self.print_layer_reduction(
            f"{block_name}.branch1.0",
            orig1,
            len(keep1)
        )
        
        self.print_layer_reduction(
            f"{block_name}.branch2.0",
            orig2,
            len(keep2)
        )
        self.print_layer_reduction(
            f"{block_name}.branch2.1",
            orig2_second,
            len(keep2_second)
        )
        self.print_layer_reduction(
            f"{block_name}.branch3.0",
            orig3,
            len(keep3)
        )
        self.print_layer_reduction(
            f"{block_name}.branch3.1",
            orig3_second,
            len(keep3_second)
        )

        self.print_layer_reduction(
            f"{block_name}.branch4.0",
            orig4,
            len(keep4)
        )

        # ------------------------------------------
        # UPDATE NEXT BLOCK INPUTS
        # ------------------------------------------
        
        if next_block is not None:
        
            self.prune_input_channels(
                next_block.branch1x1[0],
                kept_channels
            )
        
            self.prune_input_channels(
                next_block.branch3x3[0],
                kept_channels
            )

            self.prune_input_channels(
                next_block.branch5x5[0],
                kept_channels
            )
            
            self.prune_input_channels(
                next_block.branch_pool[1],
                kept_channels
            )
        
            print("Next block inputs updated")
        # If last block, update classifier
        if next_block is None:
        
            final_features = len(keep1) + len(keep2_second) + len(keep3_second) + len(keep4)
        
            old_linear = self.linear
        
            new_linear = nn.Linear(
                final_features,
                old_linear.out_features
            ).cuda()
        
            # copy overlapping weights
            min_features = min(
                old_linear.in_features,
                final_features
            )
        
            new_linear.weight.data[:, :min_features] = \
                old_linear.weight.data[:, :min_features]
        
            new_linear.bias.data = old_linear.bias.data.clone()

            self.linear = new_linear
        
            print(
                "Updated final linear:",
                final_features,
                "->",
                old_linear.out_features
            )
        
        return kept_channels