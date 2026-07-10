# meme-finder

Busca semântica de memes com IA — 100% gratuito e rodando local, sem nenhuma API paga.

Dois modos de uso:

1. **Descrever o meme** que você quer ("aragorn gritando for frodo") e a busca acha na sua coleção.
2. **Arrastar/colar o print da conversa** e um VLM local interpreta o contexto e sugere o meme perfeito pra responder.

Funciona em português. Seus memes nunca saem da sua máquina.

## Como funciona

Cada imagem vira um vetor de 512 números (embedding CLIP) que representa seu
conteúdo semântico. Sua busca em texto vira um vetor no mesmo espaço matemático
(encoder multilíngue alinhado), e o ChromaDB retorna as imagens mais próximas
por similaridade de cosseno. No modo print, um VLM rodando no Ollama lê o
screenshot da conversa e gera a query automaticamente.

```
cli.py / app.py            # entradas (terminal e interface web)
meme_finder/
├── embeddings.py          # CLIP imagem + texto multilíngue (mesmo espaço vetorial)
├── store.py               # ChromaDB local (busca por cosseno, dedup por arquivo)
├── indexer.py             # varre pastas de imagens, indexação incremental
├── seed.py                # popula o acervo com templates do Imgflip (API pública)
└── screenshot.py          # print -> VLM (Ollama) -> query de busca
```

## Instalação (Ubuntu/Linux)

Requisitos: Python 3.10+ e ~3GB de disco (modelos + dependências).

```bash
git clone https://github.com/eduarda-manentii/meme-finder.git
cd meme-finder
chmod +x run.sh
./run.sh seed        # cria o venv, instala tudo e popula com ~100 templates do Imgflip
```

O `run.sh` cuida do ambiente virtual sozinho — você nunca precisa rodar
`source .venv/bin/activate`. A primeira execução baixa os modelos CLIP
(~1GB, ficam em cache) e demora alguns minutos.

### Modo print (opcional, exige Ollama)

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llava            # VLM de visão (~4.7GB)
```

Sem GPU, o llava leva de 30s a alguns minutos por print (roda em CPU).
Alternativa mais rápida e mais fraca: `ollama pull moondream` e troque
`DEFAULT_MODEL` em `meme_finder/screenshot.py`.

## Uso

### Interface web

```bash
./run.sh app
```

Abra **http://localhost:8420**. Arraste o print (ou Ctrl+V direto da área de
transferência) no painel esquerdo — os memes aparecem à direita, melhor match
em destaque. A busca por texto fica abaixo da zona de drop e funciona mesmo
sem Ollama.

### Terminal

```bash
./run.sh seed                              # popula/atualiza o acervo do Imgflip
./run.sh index ~/minha-pasta-de-memes      # indexa seus próprios memes
./run.sh search "namorado distraído"       # busca por descrição
./run.sh print ~/Downloads/conversa.png    # print -> meme (exige Ollama)
```

Adicione seus memes: jogue as imagens numa pasta e rode `index` — é
incremental, só processa arquivos novos. Acervo pessoal e templates do
Imgflip convivem no mesmo índice.

## Problemas comuns

| Sintoma | Causa | Solução |
|---|---|---|
| `Comando 'python' não encontrado` | venv não ativado | Use `./run.sh ...` que dispensa ativação |
| Busca retorna vazio | Índice sem memes | Rode `./run.sh seed` |
| `Nothing found on disk` (Chroma) | Índice corrompido (processo interrompido) | `rm -rf .chroma` e rode `seed`/`index` de novo |
| `Não consegui falar com o Ollama` | Ollama não instalado/rodando | Veja a seção "Modo print" acima |
| Print demora minutos | VLM em CPU | Normal sem GPU; teste o `moondream` |

## Testes

```bash
.venv/bin/pip install pytest
.venv/bin/python -m pytest tests/ -v
```

13 testes de contrato — modelos e rede mockados (indexação incremental,
resiliência a imagem corrompida, dedup da busca, autorização do endpoint
de mídia, parsing do Ollama, índice vazio). Qualidade de busca não se testa
com assert: monte um golden set (query real -> meme esperado) e meça
recall@10 ao trocar modelos.

## Roadmap

- [ ] Indexação rica: passar cada meme pelo VLM uma vez (referência cultural,
      emoção, texto via OCR) e indexar também esse texto — melhora muito
      cenas de filme/série.
- [ ] Reranking: VLM julga o top-10 contra o print antes de exibir.
- [ ] Suporte a GIFs animados e vídeos curtos.

## Licença e créditos

Uso pessoal. Templates de memes vêm da API pública do
[Imgflip](https://imgflip.com/api); os direitos das imagens pertencem aos
respectivos donos. Stack: [sentence-transformers](https://sbert.net)
(CLIP + multilingual), [ChromaDB](https://trychroma.com),
[Ollama](https://ollama.com), [FastAPI](https://fastapi.tiangolo.com).
