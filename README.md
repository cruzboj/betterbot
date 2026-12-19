# Project - BetterBot

run dockerfile:
```
docker compose up -d
```

to enter jupyter server http://localhost:8888


or check genarated jupter url:
```
docker logs betterbot_container
```


requires-python = "==3.12.*"

for local run GPU users , cu130 50serise , cu126 40serise
```
[X] uv add --index https://download.pytorch.org/whl/cu124 torch torchvision torchaudio 
[X] uv add --index https://download.pytorch.org/whl/cu126 torch torchvision torchaudio
uv add --index https://download.pytorch.org/whl/cu130 torch torchvision torchaudio
```



in figure file , i want to create the subject & date it was created

run all prob 
```
docker exec -it betterbot_container python -m src.run_prob
```

check GPU process commend
```
docker exec betterbot_container nvidia-smi
```

kill process (PID) commend
```
docker exec betterbot_container sh -c "kill <PID>"
```








token.csv
surprisal: how wrong the guess was. 
max_prob: top choice in that iteration token
entropy: the spread out of iteration tokens
self_certainty: the unlikely tokens, how firmly junk is ruled out
renyi: distance from a completely even spread
fisher_rao: 