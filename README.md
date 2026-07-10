# Super-resolução de imagens com Deep Learning

Projeto desenvolvido para a disciplina **Tópicos Especiais em Matemática Aplicada** com o objetivo de reconstruir imagens de alta resolução (HR) a partir de imagens de baixa resolução (LR). A implementação utiliza uma versão adaptada da **ESRGAN** (*Enhanced Super-Resolution Generative Adversarial Network*) para realizar ampliação de imagens em **2×**.

O notebook reúne todo o fluxo do experimento: download e preparação do dataset, definição da arquitetura, treinamento, geração de checkpoints, inferência e comparação visual com interpolação bicúbica.

## Objetivos

- estudar super-resolução aplicada a imagens;
- implementar um gerador baseado em blocos RRDB;
- treinar uma GAN com perdas de pixel, perceptual e adversarial;
- comparar a saída do modelo com o redimensionamento bicúbico;
- analisar a evolução do modelo e suas limitações visuais.

## Arquitetura

O modelo é composto por dois elementos principais:

- **Gerador ESRGAN:** utiliza blocos *Residual in Residual Dense Block* (RRDB), conexões residuais e `PixelShuffle` para ampliar a imagem em 2×. A configuração usada possui 6 blocos RRDB e aproximadamente 4,54 milhões de parâmetros.
- **Discriminador VGG-style:** classifica imagens reais e geradas para orientar o aprendizado adversarial. A versão adaptada possui aproximadamente 7,07 milhões de parâmetros.

O treinamento combina:

- **Charbonnier Loss:** mede a diferença entre os pixels da imagem gerada e da imagem original;
- **Perceptual Loss:** compara características extraídas por uma VGG19 pré-treinada;
- **RaGAN Loss:** aplica aprendizado adversarial relativístico para favorecer texturas visualmente mais realistas.

## Dataset

O projeto utiliza o **DIV2K**, conjunto de dados de referência para super-resolução formado por 800 imagens de alta resolução para treinamento. O próprio notebook baixa e extrai automaticamente o arquivo `DIV2K_train_HR.zip`.

Durante o treinamento, cada imagem passa pelas seguintes etapas:

1. recorte aleatório da imagem HR;
2. aplicação aleatória de espelhamento horizontal, vertical e rotação de 90°;
3. redução bicúbica da imagem para produzir a entrada LR;
4. conversão das imagens para tensores.

Na configuração registrada no notebook, os pares possuem resolução de `96 × 96` para a entrada LR e `192 × 192` para a imagem HR.

## Estrutura do projeto

```text
super-resolucao-com-deep-learning/
├── SuperResolution.ipynb
└── README.md
```

O arquivo `SuperResolution.ipynb` contém a implementação completa, organizada em:

- introdução e fundamentação do problema;
- download do DIV2K;
- criação do dataset customizado;
- funções de perda;
- gerador ESRGAN com blocos RRDB;
- discriminador VGG-style e RaGAN;
- treinamento com warmup e checkpoints;
- carregamento do modelo para inferência;
- testes visuais individuais e em lote;
- comparação entre as épocas 60 e 100;
- discussão dos resultados e limitações.

## Configuração do experimento

Os principais hiperparâmetros usados foram:

| Parâmetro | Valor |
|---|---:|
| Fator de ampliação | 2× |
| Tamanho HR | 192 × 192 |
| Tamanho LR | 96 × 96 |
| Blocos RRDB | 6 |
| Canais base | 64 |
| *Growth rate* | 32 |
| *Batch size* | 8 |
| Épocas | 100 |
| Warmup | 20 épocas |

As primeiras 20 épocas treinam somente o gerador, usando as perdas de pixel e perceptual. Nas 80 épocas restantes, o discriminador e a perda adversarial são ativados. O treinamento utiliza precisão mista, escalonamento cosseno da taxa de aprendizado e checkpoints a cada 10 épocas.

## Como executar

O notebook foi preparado para o **Google Colab**, preferencialmente com uma GPU ativada.

1. Abra `SuperResolution.ipynb` no Google Colab.
2. Acesse **Ambiente de execução > Alterar o tipo de ambiente de execução** e selecione uma GPU.
3. Execute as células em ordem.
4. Autorize a montagem do Google Drive quando solicitado.
5. Aguarde o download automático do DIV2K e o início do treinamento.

Os checkpoints e resultados são gravados por padrão em:

```text
/content/drive/MyDrive/ESRGAN_checkpoints
```

Para retomar um treinamento interrompido, altere `resume_path` no dicionário `CONFIG`:

```python
CONFIG = {
    # demais parâmetros...
    "resume_path": "/content/drive/MyDrive/ESRGAN_checkpoints/checkpoint_epoch_50.pth"
}
```

O treinamento completo é computacionalmente intensivo. Em caso de falta de memória, reduza `batch_size`, `hr_size` ou `num_rrdb`.

## Dependências

As principais bibliotecas utilizadas são:

- Python;
- PyTorch;
- Torchvision;
- Pillow;
- NumPy;
- Matplotlib;
- Requests;
- tqdm;
- Google Colab.

O modelo VGG19 usado pela perda perceptual requer o download de pesos pré-treinados. No Colab, a maior parte das dependências já está disponível.

## Inferência

Após o treinamento, o notebook permite carregar um checkpoint e aplicar o gerador a uma imagem PIL ou a um caminho de arquivo. A função `upscale_esrgan` retorna a imagem original e a imagem ampliada em 2×:

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

generator = RRDBGenerator(num_rrdb=6, channels=64, growth_rate=32)
checkpoint = torch.load(
    "/content/drive/MyDrive/ESRGAN_checkpoints/checkpoint_epoch_100.pth",
    map_location=device,
)

generator.load_state_dict(checkpoint["generator_state_dict"])
generator.to(device).eval()

_, imagem_sr = upscale_esrgan("imagem.jpg", generator, device)
imagem_sr.save("imagem_sr.jpg")
```

É importante criar o gerador com a mesma configuração usada no treinamento antes de carregar os pesos.

## Artefatos gerados

Ao final da execução, podem ser produzidos:

- `checkpoint_epoch_10.pth` até `checkpoint_epoch_100.pth`;
- `generator_final.pth`;
- `training_history.png`;
- imagens ampliadas durante os testes.

Os pesos treinados e o dataset não estão versionados neste repositório.

## Resultados

O treinamento registrado foi concluído por 100 épocas em uma GPU Tesla T4. A análise qualitativa mostrou que a ESRGAN produz imagens mais nítidas que a interpolação bicúbica, principalmente em bordas e regiões de alto contraste, preservando adequadamente cores e tonalidades.

Entre as épocas 60 e 100, foi observada redução de artefatos e maior definição das bordas. Ainda assim, estruturas muito finas, padrões diagonais e texturas orgânicas complexas podem apresentar distorções ou borramento residual.

O experimento não realizou uma avaliação sistemática com métricas como PSNR, SSIM, LPIPS ou FID. Portanto, as conclusões apresentadas são principalmente qualitativas.

## Limitações

- a arquitetura usa 6 blocos RRDB, enquanto a ESRGAN original utiliza uma rede maior;
- o treinamento foi limitado a imagens HR de `192 × 192` e *batch size* 8;
- GANs podem criar detalhes plausíveis que não existem na imagem original;
- podem surgir artefatos em fios, grades, tecidos e outras estruturas delicadas;
- os testes usam imagens do conjunto de treinamento, não um conjunto de validação independente.

## Conclusão

O projeto demonstra uma implementação funcional e adaptada da ESRGAN para super-resolução 2×. Mesmo com restrições computacionais, o modelo apresentou melhoria visual em relação à interpolação bicúbica e serve como base para novos experimentos com arquiteturas maiores, métricas quantitativas e conjuntos independentes de validação e teste.
