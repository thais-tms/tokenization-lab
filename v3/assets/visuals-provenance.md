# Registro de imagens e gráficos

## Ilustração da mastigação

Arquivo: `chewing-editorial.png`.

Produzida com a ferramenta integrada ImageGen, sem CLI ou API externa configurada pelo projeto. O arquivo original foi copiado para o projeto, sem cortar ou alterar a imagem. Usada como ilustração conceitual junto à analogia da mastigação, com legenda em português e inglês.

Prompt final:

> Use case: scientific-educational. Asset type: an editorial illustration for a sober university-level bilingual NLP website, explaining the analogy between chewing food and tokenizing text. Create ONE wide horizontal illustration, about 3:2 composition. Show a tasteful side profile cutaway of a human mouth at the left, simplified anatomically plausible teeth gently breaking an abstract piece of food into small pieces; a thin flowing arc carries small angular fragments to the right, where they become neatly arranged rectangular token tiles in a loose sequence. No full digestive organs, no gore. The meaning is breaking input into manageable units, not a medical chart. Restrained mature visual style: precise graphite / engraved ink linework mixed with flat muted sage green, slate blue, dusty terracotta and parchment cream color fields, cream background #f7f6f2, generous negative space, delicate paper texture. Elegant scientific editorial illustration, calm and sophisticated, no childlike cartoons, no faces on objects, no AI robot imagery, no digital gradients, no visual clutter, no arrows or labels or text, no letters, no logos, no watermark. Keep all artwork away from the image edges. This should feel like a contemporary academic essay illustration, not a vintage horror anatomy plate.

## Esquema de GPT

Construído em HTML/CSS, com rótulos bilíngues e formas vetoriais. Fluxo: texto → tokenizador BPE → GPT → distribuição para o próximo token. É um esquema conceitual simplificado, com segmentação ilustrativa, não uma reprodução da arquitetura interna de um modelo específico.

## Gráfico refeito

`chart-counts.json`: dados e segmentações recalculados pelo spaCy e BERT, usando exatamente os textos do Exemplo 3 do Markdown.

`token-counts-pt.svg`, `token-counts-en.svg` e PNGs correspondentes: versões desenhadas com Matplotlib, com eixos lineares a partir de zero e valores explícitos em cada barra. A página incorpora os SVGs e usa o JSON para inspeção das amostras.

O gráfico de distribuição de subpalavras em seis idiomas (Figura 4) permanece o original. Seus dados brutos não foram reconstruídos a partir da imagem.
