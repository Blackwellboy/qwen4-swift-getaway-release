# Verify deployment and rehearse rollback

Use a reserved idle host. Keep the previous image ID, bundle and edit hashes, command, settings, restart policy, health response and a known-good generation result. Save these privately and redact credentials. Leave unrelated services alone.

Use a fresh prefix, socket, port and cache directory for each attempt. Follow the [verified launch instructions](README.md#start-a-local-server). Use an approved thermal guard scoped to your own job.

## Confirm the running instance

Inspect both containers and save their full IDs before testing.

~~~bash
docker inspect --format '{{.Id}} {{.Name}} {{.Image}} {{json .Args}} {{json .Mounts}}' "$NAME"_engine "$NAME"_http
~~~

Check the image ID, loopback address, port and socket. Both containers should mount the verified bundle read-only at /weights. In dense mode the engine reads /weights/base_dense_bf16. In NVFP4 mode it reads /nvfp4_weights from the verified read-only prefill mount. Confirm the tokenizer still uses /weights/base_dense_bf16.

If verification fails, check the pinned edit digest, shard mapping and selected prefill folder. Rebuild into a fresh directory if necessary. Never edit a hard-linked source in place. If launch fails partway through, identify any container created by that attempt before cleanup.

## Rollback rehearsal

Stop only your own recorded test container IDs, HTTP first and engine second. Keep the original bundle intact. On a reserved test host, launch a test copy of the previous known-good configuration under a fresh name and port. Compare the model listing, completed generation and health response with the recorded baseline. Stop the rehearsal containers and confirm the host is clear. Leave production restoration to the owner.
