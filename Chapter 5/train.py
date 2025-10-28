import argparse
import os
import pprint
from os import path
import torch
import numpy as np
import time

from gan_training import utils
from gan_training.train import Trainer
from gan_training.logger import Logger
from gan_training.inputs import get_dataset
from gan_training.distributions import get_zdist
from gan_training.eval import Evaluator
from gan_training.config import load_config, build_specgan, build_optimizers
from clusterers.random_labels import RndClusterer
from clusterers.crp_clusterer import CRPClusterer


torch.backends.cudnn.benchmark = True

# Arguments
parser = argparse.ArgumentParser()
parser.add_argument('config', type=str, help="Relative path to config file")

args = parser.parse_args()
config = load_config(args.config, 'configs/default_audio.yaml')
out_dir = config['training']['out_dir']


def main():
    pp = pprint.PrettyPrinter(indent=1)
    pp.pprint(config)
    batch_size = config['training']['batch_size']
    num_k = config['condition']['num_k']

    # Check if directories exist, if not create them
    checkpoint_dir = path.join(out_dir, 'chkpts')
    if not path.exists(out_dir):
        os.makedirs(out_dir)
    if not path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Retrieve indexed dataset
    train_dataset, _ = get_dataset(
        name=config['data']['type'],
        data_dir=config['data']['train_dir'],
        size=config['data']['img_size'],
        labels=config['data']['nlabels'])
    image_num = len(train_dataset)
    print(f'Number of training audio files: {image_num}')

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        num_workers=12,
        shuffle=True,
        pin_memory=True,
        sampler=None,
        drop_last=True)

    eval_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        num_workers=12,
        shuffle=False,
        pin_memory=True,
        sampler=None,
        drop_last=False)

    # Collate all ground truth labels for evaluation
    data_label_ims = np.zeros(image_num, dtype=int)
    for _, real_label, real_index in eval_loader:
        data_label_ims[real_index] = real_label
    label_num = len(np.unique(data_label_ims))

    # Build networks for training
    generator, discriminator, encoder, multi_gauss = build_specgan(config)

    # Add all networks to device
    generator = generator.to(device)
    discriminator = discriminator.to(device)
    encoder = encoder.to(device)
    multi_gauss = multi_gauss.to(device)

    g_optimizer, d_optimizer, q_optimizer = build_optimizers(generator, discriminator, encoder, config)

    # Logger
    logger = Logger(log_dir=path.join(out_dir, 'logs'),
                    img_dir=path.join(out_dir, 'imgs'),
                    label_mode_dir=path.join(out_dir, 'label_mode'),
                    mode_label_dir=path.join(out_dir, 'mode_label'),
                    sorted_mode_label_dir=path.join(out_dir, 'sorted_mode_label'))

    # Noise Distribution
    zdist = get_zdist(config['z_dist']['type'], config['z_dist']['dim'], device=device)

    # Test samples
    ntest = config['training']['ntest']
    z_test = zdist.sample((ntest,))

    # If training should resume from a previous checkpoint, load stats
    if config['training']['resume']:
        ckpt = torch.load(path.join(checkpoint_dir, 'init_GD.pkl'))
        generator.load_state_dict(ckpt['generator'])
        discriminator.load_state_dict(ckpt['discriminator'])
        encoder.load_state_dict(ckpt['encoder'])
        g_optimizer.load_state_dict(ckpt['g_optimizer'])
        d_optimizer.load_state_dict(ckpt['d_optimizer'])
        q_optimizer.load_state_dict(ckpt['q_optimizer'])
        init_epochs = ckpt['init_epochs']
        crp_epochs = ckpt['crp_epochs']
    else:
        init_epochs = 0
        crp_epochs = 0

    # Evaluator
    evaluator = Evaluator(
        generator,
        encoder,
        multi_gauss,
        train_loader=train_loader,
        batch_size=batch_size,
        device=device)

    # Trainer
    trainer = Trainer(generator,
                      discriminator,
                      encoder,
                      g_optimizer,
                      d_optimizer,
                      q_optimizer)

    print('Start Stage 1 - Initialization Training')
    clusterer = RndClusterer(num_k)
    count = 0
    time_start = time.time()
    # Stage 1 initialization training loop to capture modes in each GAN
    while init_epochs < config['training']['init_epochs']:
        for j, data in enumerate(train_loader):
            x_real, y, _ = data

            count += batch_size

            x_real, y = x_real.to(device), y.to(device)

            # If using random cluster labels, replace ground truth with them
            if config['data']['ngt'] is True:
                y = clusterer.get_labels(x_real, y).to(device)

            z = zdist.sample((batch_size,))

            dloss_real, dloss_fake, reg = trainer.discriminator_trainstep(x_real, y, z, condition=False)

            # If using random cluster labels, replace ground truth with them
            if config['data']['ngt'] is True:
                y = clusterer.get_labels(x_real, y).to(device)

            z = zdist.sample((batch_size,))

            gloss = trainer.generator_trainstep(y, z, condition=False)

            time_end = time.time()
            elapsed = time_end - time_start
            time_start = time.time()
        print('init: [time %4d] [epoch %4d, n %4d] g_loss = %.4f, d_loss_real = %.4f， d_loss_fake = %.4f, reg=%.4f'
              % (elapsed, init_epochs, count, gloss, dloss_real, dloss_fake, reg))


        if init_epochs % 1 == 0:
            print('Creating samples...')
            x_test, y_test = utils.get_nsamples(train_loader, ntest)
            z_test = zdist.sample((ntest,))
            x = evaluator.create_samples(z_test, clusterer.get_labels(x_test, y_test).to(device))
            logger.add_imgs(x, 'init/all', count)

            if config['condition']['conditioning'] != "unconditional":
                cat_imgs = []
                for y_inst in range(num_k):
                    x = evaluator.create_samples(z_test, y_inst)
                    logger.add_imgs(x, 'init/%02d' % y_inst, count)
                    cat_imgs.append(x[:8])

                cat_imgs = torch.cat(cat_imgs, dim=0)
                logger.add_imgs(cat_imgs, 'init/cat', count, nrow=8)

        init_epochs += 1

    print('Saving backup...')
    outdict = {
        "generator": generator.state_dict(),
        "discriminator": discriminator.state_dict(),
        "encoder": encoder.state_dict(),
        "multi_gauss": multi_gauss.state_dict(),
        "g_optimizer": g_optimizer.state_dict(),
        "d_optimizer": d_optimizer.state_dict(),
        "q_optimizer": q_optimizer.state_dict(),
        "config": config,
        "init_epochs": init_epochs,
        "crp_epochs": 0,
    }
    torch.save(outdict, os.path.join(checkpoint_dir, "init_GD.pkl"))

    print('Start crp training from epoch')
    clusterer = CRPClusterer(num_k=num_k, multi_gauss=multi_gauss, epoch_1=config['acrp']['cluster_epoch_1'],
                             epoch_2=config['acrp']['cluster_epoch_2'])
    # epoch_idx = 0
    while crp_epochs < config['acrp']['n_epoch']:
        crp_epochs += 1

        # training encoder
        print('Start encoder training...')
        count_q = 0
        it = 0
        while count_q < config['acrp']['n_q']:
            count_q += batch_size
            it += 1
            y = clusterer.sample_y(batch_size)
            target_embeds = multi_gauss.get_means(y)

            z = zdist.sample((batch_size,))
            q_loss = trainer.encoder_trainstep(y, z, target_embeds)
            if it % 100 == 0:
                print('encoder: [epoch %0d n_q %4dk] q_loss = %.4f' % (crp_epochs, count_q // 1000, q_loss))

        # Calculate cluster purity before CRP
        purity_score = evaluator.compute_purity_score()
        print('[epoch %0d] purity: %.4f' % (crp_epochs, purity_score))

        # Gather real audio embeddings from trained encoder
        print('Collecting real audio embeddings')
        embedding_ims = torch.zeros(image_num, config['multi_gauss']['embed_dim']).to(device)
        with torch.no_grad():
            for x_real, _, index in eval_loader:
                x_real = x_real.to(device)
                im_embeddings = encoder(x_real)
                embedding_ims[index, :] = im_embeddings

        # Run CRP on real audio embeddings against IGMM
        print('Perform CRP')
        mid_results, record_multi_gauss = clusterer.crp(embedding_ims, record=True,
                                                        dim_reduce=config['multi_gauss']['dim_reduce'])

        # vis count distribution
        y_range, x_ticks = None, None
        for e1 in range(len(mid_results)):
            for e2 in range(len(mid_results[e1])):
                mid_picked_class = mid_results[e1][e2]
                filename = f'{crp_epochs}_{e1}_{e2}'
                y_range, x_ticks = logger.vis_real_data_training_procedure(mid_picked_class, data_label_ims, num_k,
                                                                           label_num, \
                                                                           filename, y_range, x_ticks)

        # add prior distribution
        logger.add('distribution', 'distribution', clusterer.distribution, crp_epochs)

        # training G & D
        count_gd = 0
        gd_epochs = 0
        while gd_epochs < config['acrp']['gd_epochs']:
            for j, data in enumerate(train_loader):
                x_real, y, index = data

                count_gd += batch_size

                x_real, y = x_real.to(device), y.to(device)
                y = clusterer.get_labels(index).to(device)

                # Discriminator updates
                z = zdist.sample((batch_size,))
                dloss_real, dloss_fake, reg = trainer.discriminator_trainstep(x_real, y, z, condition=True)

                # Generators updates
                z = zdist.sample((batch_size,))
                gloss = trainer.generator_trainstep(y, z, condition=True)

            gd_epochs += 1
            print('GANs: [epoch %0d, n %4dk] g_loss = %.4f, d_loss_real = %.4f, d_loss_fake = %.4f, reg=%.4f'
                  % (gd_epochs, count_gd // 1000, gloss, dloss_real, dloss_fake, reg))

            if gd_epochs % 1 == 0:
                print('Creating samples...')
                x_test, y_test = utils.get_nsamples(train_loader, ntest)
                z_test = zdist.sample((ntest,))
                rndclusterer = RndClusterer(num_k)
                x = evaluator.create_samples(z_test, rndclusterer.get_labels(x_test, y_test).to(device))
                logger.add_imgs(x, 'acrp_gd/all', count_gd)

                if config['condition']['conditioning'] != "unconditional":
                    cat_imgs = []
                    for y_inst in range(num_k):
                        x = evaluator.create_samples(z_test, y_inst)
                        logger.add_imgs(x, 'acrp_gd/%02d' % y_inst, count_gd)
                        cat_imgs.append(x[:8])

                    cat_imgs = torch.cat(cat_imgs, dim=0)
                    logger.add_imgs(cat_imgs, 'acrp_gd/cat', count_gd, nrow=8)

        # Sample
        print('Creating samples...')
        x = evaluator.create_samples(z_test, clusterer.sample_y(z_test.shape[0]).to(device))
        logger.add_imgs(x, 'acrp/all', crp_epochs)

        cat_imgs = []
        for y_inst in range(num_k):
            x = evaluator.create_samples(z_test, y_inst)
            logger.add_imgs(x, 'acrp/%02d' % y_inst, crp_epochs)
            cat_imgs.append(x[:8])

        cat_imgs = torch.cat(cat_imgs, dim=0)
        logger.add_imgs(cat_imgs, 'acrp/cat', crp_epochs, nrow=8)

        # Backup
        print('Saving backup...')
        outdict = {
            "generator": generator.state_dict(),
            "discriminator": discriminator.state_dict(),
            "encoder": encoder.state_dict(),
            "multi_gauss": multi_gauss.state_dict(),
            "g_optimizer": g_optimizer.state_dict(),
            "d_optimizer": d_optimizer.state_dict(),
            "q_optimizer": q_optimizer.state_dict(),
            "config": config,
            "init_epochs": config['training']['init_epochs'],
            "crp_epochs": crp_epochs,
        }
        torch.save(outdict, os.path.join(checkpoint_dir, 'model_%03d.pkl' % crp_epochs))
        logger.save_stats('stats_%03d.p' % crp_epochs)


if __name__ == '__main__':
    main()
