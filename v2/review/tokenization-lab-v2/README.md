# Tokenization Lab — V2

Protótipo local de uma nova organização pedagógica. A V1 permanece intacta em
`../dist/`; o fluxo de publicação existente não foi alterado.

## Abrir

Abra `preview.html` diretamente no navegador. Essa versão incorpora o código
JavaScript e a leitura completa; mantenha a pasta `assets` ao lado do arquivo.
Não exige instalação, conexão nem serviços de modelos.

Para desenvolver com módulos, execute na raiz do repositório:

```sh
python3 -m http.server 8124 --bind 127.0.0.1
```

Acesse `http://127.0.0.1:8124/v2/`.

## Proposta

- Fundamentos como uma visão geral completa: ideia → comparação → aplicações → vetores.
- Três níveis comparados sobre a mesma entrada, atualizados juntos.
- BPE, WordPiece e Unigram em uma área compartilhada, com estados preservados.
- Aplicações em diálogos acessíveis que retornam ao ponto de leitura.
- Texto detalhado em uma camada opcional, sem ocupar toda a primeira leitura.
- Animações para revelar a divisão, acompanhar fusões e consultar embeddings.
- Português e inglês; layout responsivo, navegação por teclado e movimento reduzido.

## O que cada demonstração representa

A comparação usa regras didáticas locais: palavras/números/pontuação, pontos de
código ou bytes UTF-8 e um vocabulário pequeno de subpalavras. A saída de
subpalavras não é apresentada como saída de um modelo treinado.

BPE conta pares adjacentes e faz uma fusão por passo no corpus informado.
WordPiece mostra inferência gulosa em um vocabulário editável, com continuações
`##` e `[UNK]` para a palavra inteira quando não há cobertura completa.
Unigram compara duas segmentações de `banana`, normalizando os pesos informados
e multiplicando as probabilidades das peças; não simula o treinamento.
IDs e embeddings são ilustrativos. Não há requisições a APIs de tokenização.

## Proveniência

`assets/original-lessons.json` preserva os textos de aprofundamento da V1,
extraídos das duas versões de `../dist/index.html`. São as explicações adaptadas
da V1, não uma reprodução literal integral do Markdown original. A camada
principal foi reescrita e resumida para esta proposta. A fonte original continua
ligada no rodapé. As imagens e a fonte foram reaproveitadas dos arquivos da V1.

## Verificação e geração

```sh
node v2/tests/core.test.mjs
node --check v2/app.js
node v2/build-preview.mjs
```

Sempre regenere `preview.html` após editar os módulos, os estilos ou a leitura.
A geração é determinística e não modifica os arquivos da V1.
