---
layout: post
title: "Chain of Thought increases resolution"
date: 2026-12-09
---

I recently watched [this video by 3Blue1Brown](https://www.youtube.com/watch?v=qbsb9DpdZ6s) about viewing LLMs from the perspective of compression. It made me think of Chain of Thought (CoT) as a way to increase the resolution of the LLM's probability distribution. This article presents that view.

## What is Chain of Thought

While people love to look at Chain of Thought, and it's a tool for interpretability, in some sense it has zero impact on the real world. The only things that actually have an impact are tool calls and messages to the user; CoT just changes the probabilities of different tool calls being made (and adds costs and latency). If we could remove all CoT and the models still behaved exactly the same, it would save us a lot of money and time without any negative effects.

The important thing to take away is that CoT is a way for the model to change the probability of its next action, not an action in itself.

## LLMs as compression

3Blue1Brown portrays an LLM in the following, simplified way, with a tokenizer that consists only of single letters and a few other symbols:

![3Blue1Brown Screenshot](/assets/images/2026-12-09-chain-of-thought/3b1b_probs.png)

We see all the symbols available to the LLM on a line, their width representing their probability given previous context. And for any sampled symbol, you can then produce another number line, with probabilities adjusted given the previously sampled symbol. And so on. This way, a single number can represent the full output of an LLM, if it's precise enough: it represents the position on the line of symbols, and then the position on the line of symbols that follows from the previous one, and so on.

Training an LLM changes the probabilities of the symbols given any previous text. An infinitely trained LLM with infinite precision would produce the optimal output at every position, and nothing could improve over randomly sampling from its conditional distribution at every step: no CoT would be needed, because it would make the exact same tool calls without it. However, there are limitations in practice.

## A simplified model of Chain of Thought

To explain and visualize the limits of LLMs from a viewpoint of compression, I want to present a very simplified model: the tokenizer is binary (0 or 1), and each symbol can only take one of five probability values: 0, 0.25, 0.5, 0.75, 1.

![Binary probabilities](/assets/images/2026-12-09-chain-of-thought/binary_probs.png)

In this case, you cannot represent a fine grained probability distribution, and thus any rollout you will produce by repeated sampling will very quickly accumulate errors.

But you could simply sample 100 bits before sampling the one you care about, then throw them away. This means that there are 2^100 paths that you can take to get to that next bit. If you can simply control the next bit probability distribution at the end of each of those 2^100 paths, and the likelihood of each path through its intermediate probabilities, you have 4^100 times finer resolution for the next bit than if you simply sampled the next bit directly.

This is what a CoT is: you sample repeatedly to increase the distribution's resolution in a multiplicative manner, and then throw away intermediate tokens (in the sense that they have no direct effect on the environment, except for the time and energy they take, and the effect they have on the tokens you actually make use of).

## Limits to compression

There are many things that cause limitations to the resolution of the next-token probability distribution. Here are three, though I'm sure there are more:

1. Numerical inaccuracy
2. Expressivity limits
3. Undertrained model

In realistic LLMs, the numerical accuracy of operations can matter: if each token is represented by a 4-bit number, it cannot take on very many values. But the bf16 format (with an fp32 softmax) that is normally used here can represent quite a lot of numbers, and other factors are usually the limit long before this one.

Expressivity limits come from things like the expressivity of the LM head (which has to project from a relatively small latent to a huge vocabulary space) or underparameterization of the model (which makes search for the right combination of parameters that would produce the right probability distribution in any given context much harder; SGD and its variants are just search algorithms). A wider model dimension can help, as can more parameters (there are ways to increase the two independently, and I'm curious which is more important, though I haven't run the experiment). And of course, a better model architecture is useful as well.

I'm not sure I would exactly count undertraining. After all, it's not a limitation to resolution, it just makes the distribution wrong. Its effects are the same though, which makes it a good analogy.

## Conclusion

This is a fun way of thinking about the role of CoT in LLMs. There are obviously connections to posttraining (What is the minimal unit you should reward for fine-grained credit assignment? Why does GRPO work well with CoT? How much does CoT help quickly adjust the distribution from the pretraining distribution to the posttrained one? etc.), but mostly, I just find it interesting.

```bibtex
@misc{snimu2026chainofthought,
  author = {Sebastian M{\"u}ller},
  title = {Chain of Thought increases resolution},
  year = {2026},
  month = {dec},
  url = {https://snimu.github.io/2026/12/09/chain-of-thought.html}
}
```

