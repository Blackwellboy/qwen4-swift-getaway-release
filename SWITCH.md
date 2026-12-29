# Moving from the V5.9.2 version, and going back

The two versions share nothing on disk and use different container names, so the old one stays ready while you try this one. They do not fit in memory together.

## Moving

1. Note how your current one is started: its container names, port and folder.
2. Stop it with `docker stop`, HTTP first, engine second. Do not remove it.
3. In a new clone: `./swift.sh install`, then `./swift.sh start`, then `./swift.sh check`.
4. Point your programs at port 8014, or start with `PORT=` set to your old port. The model name is the same.

## Going back

1. `./swift.sh stop`
2. `docker start` your old engine container, wait until it is loaded, then `docker start` its HTTP container.
3. If the old containers are gone: `git checkout v5.9.2` and follow the README there. Its weights are on Hugging Face at commit `fd9f252c`.

If the old engine refuses to start because its socket already exists, remove the old containers and start under a fresh name. That is a known issue of the V5.9.2 version.

Keep the old weights until you are happy with the new version. To remove this version, run `./swift.sh stop` and delete `~/swift-getaway-v832`.
