# Method: beta, alpha and the aux input

```text
c = concat(emb(1/beta - 1), emb(1/alpha - 1))
e_uncond = UNet(x_t, t, empty_prompt, timestep_cond=None)       # stop-gradient
x0_pred = (x_t - sqrt(1-a_bar_t) * e_uncond) / sqrt(a_bar_t)
mask = Bernoulli(0.2), per image, in 2×2 latent patches
x_aux = where(mask, clamp(x0_pred), x_clean)
x_aux_t = add_noise(x_aux, SAME noise, SAME timestep)
e_aux = UNet(x_aux_t, t, prompt, concat(emb(1/beta-1), emb(0))) # stop-gradient
e_cond = UNet(x_t, t, prompt, c)                              # gradient
e_mix = beta * (alpha * e_cond + (1-alpha) * e_aux) + (1-beta) * e_uncond
loss = MSE(e_mix, noise)
```

`a_bar_t` is the cumulative alpha of the diffusion scheduler, a different value from the SG alpha.
`clamp(x0_pred)` uses the same range as the original, ±1 / VAE scaling factor.
`where` **fully replaces** the selected positions with the predicted x0. Latents are not averaged with 0.8/0.2 weights.
0.2 is the **expected replacement ratio**, and exactly 20% is not enforced for every image.
The same spatial mask is applied to all latent channels.

The original UNet weights, the VAE and the text encoder are frozen. The LoRA is applied to the q/k/v/out attention projections and the FFN
linear projections. The new `time_embedding.cond_proj` is trained and saved through `modules_to_save`.
When starting from stock SD1.5, this projection is initialized to zero.
