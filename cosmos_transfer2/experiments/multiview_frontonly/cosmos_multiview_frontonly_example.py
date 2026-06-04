# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Post-training config for Cosmos-Transfer2.5 Auto Multiview with a single front-wide camera.

Fine-tunes the 7-view AV checkpoint using only the front camera (camera_front_wide_120fov)
with HD Map control input. The model architecture stays identical (n_cameras_emb=7 for weight
compatibility), but training randomly samples only 1 view per iteration.

Usage:
    torchrun --nproc_per_node=8 --master_port=12345 -m scripts.train \
        --config=cosmos_transfer2/_src/transfer2_multiview/configs/vid2vid_transfer/config.py \
        -- experiment=transfer2_auto_multiview_front_only_post_train \
        dataloader_train.dataset.dataset_dir=/path/to/your/dataset \
        trainer.max_iter=2000 \
        checkpoint.save_iter=500 \
        job.wandb_mode=disabled
"""

import os

from hydra.core.config_store import ConfigStore

from cosmos_transfer2.multiview_config import DEFAULT_CHECKPOINT

transfer2_auto_multiview_front_only_post_train = dict(
    defaults=[
        f"/experiment/{DEFAULT_CHECKPOINT.experiment}",
        {"override /data_train": "example_multiview_front_only_train_data_hdmap"},
    ],
    job=dict(
        project="cosmos_transfer_v2p5",
        group="auto_multiview_front_only",
        name="transfer2_auto_multiview_front_only_post_train",
    ),
    checkpoint=dict(
        save_iter=500,
        load_path=DEFAULT_CHECKPOINT.s3.uri,
        load_training_state=False,
        strict_resume=False,
        load_from_object_store=dict(enabled=False),
        save_to_object_store=dict(enabled=False),
    ),
    model=dict(
        config=dict(
            train_sample_views_range=[1, 1],
            base_load_from=None,
        ),
    ),
    trainer=dict(
        max_iter=5000,
        logging_iter=100,
        callbacks=dict(
            heart_beat=dict(save_s3=False),
            iter_speed=dict(hit_thres=200, save_s3=False),
            device_monitor=dict(save_s3=False),
            every_n_sample_reg=dict(every_n=500, save_s3=False),
            every_n_sample_ema=dict(every_n=500, save_s3=False),
            wandb=dict(save_s3=False),
            wandb_10x=dict(save_s3=False),
            dataloader_speed=dict(save_s3=False),
            frame_loss_log=dict(save_s3=False),
        ),
    ),
    model_parallel=dict(
        context_parallel_size=int(os.environ.get("WORLD_SIZE", "1")),
    ),
)

cs = ConfigStore.instance()

for _item in [
    transfer2_auto_multiview_front_only_post_train,
]:
    experiment_name = [name.lower() for name, value in globals().items() if value is _item][0]  # noqa: RUF015

    cs.store(
        group="experiment",
        package="_global_",
        name=experiment_name,
        node=_item,
    )
