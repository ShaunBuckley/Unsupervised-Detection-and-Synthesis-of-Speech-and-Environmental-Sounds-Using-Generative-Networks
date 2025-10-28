# Unsupervised-Detection-and-Synthesis-of-Speech-and-Environmental-Sounds-Using-Generative-Networks
This repository contains the codebase used for my PhD thesis: Unsupervised Detection and Synthesis of Speech and Environmental Sounds Using Generative Networks.

Chapter 3 focuses on audio source separation on speech and environmental audio using a hybrid axial transformer and U-Net style model we name U-AxialNet.

Chapter 4 investigates the feasibility of class prediction through the computation of KL-divergence from a small set of known samples using a Mel-Spectrogram based VAE.

Chapter 5 explores the application of the ACRP GAN training framework introduced in https://github.com/yinghdb/MICGANs/ and the paper "Unsupervised Image Generation with Infinite Generative Adversarial Networks" to the audio domain on speech, environmental and synthetic data generation, classification and mode discovery.
We adopt their codebase for implementing the ACRP algorithm and replicating their two-stage training scheme, with scripts and functions in the 'gan_training' and 'clusterers' folders being adapted directly from their work, with our own modifications.
