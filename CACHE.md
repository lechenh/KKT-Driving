# Prepared data interface

The cache reader in kkt/cache.py expects the paper split of 100,928 scenes. Use matching coordinate frames and tokens. The compact release starts after data preparation.

* Visual directory with zero-padded shard offsets 000000.pt, 000512.pt, etc., up to 512 rows per shard. Required fields are tokens (strings), img_feat [N,128,256], status_feature [N,8], trajectory [N,8,3] (original human target).
* Physical directory with index.jsonl, one object per scene with token and relative path to a NumPy NPZ. The reader pads tracks and polygon edges across the batch.
* Physical arrays include ego_vehicle (width, front and rear offsets first), sdf_cm (signed road distance grid in cm), sdf_grid (origin and cell sizes), tracks [41,N,5 or more] (x,y,yaw,vx,vy at 10 Hz), track_valid [41,N], track_dims [N,2 or more] (length,width), initially_collided [N]. Provide the map polygon fields poly_bytes (concatenated WKB), poly_offsets, poly_layer and poly_ids. Use the original nuPlan semantic layer IDs.
* Expert NPZ contains tokens as a non-object string array and trajectory [98795,8,3] in the visual cache frame. The remaining 2,133 scenes keep their human targets. Candidate ordering and original best index must match the supplied scores.

Example for one token, using NumPy arrays and a reference prediction [8,3].

~~~python
from kkt.supervision import select
target = select(reference, candidates, fractional_pdms, original_best_index, human)
~~~

The candidate array has shape [K,8,3]. Preserve original bank order. For an empty bank use the human trajectory and omit the token from the replacement file. Save matched tokens and their targets using numpy.savez_compressed with keys tokens and trajectory. Never align separate datasets by row position alone.
