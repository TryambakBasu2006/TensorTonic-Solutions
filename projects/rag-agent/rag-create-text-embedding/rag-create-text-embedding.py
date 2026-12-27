import math


def create_chunk_embeddings(chunks, token_embeddings, attention_masks):
    if not (len(chunks) == len(token_embeddings) == len(attention_masks)):
        raise ValueError("chunks, token_embeddings, and attention_masks must have the same length.")

    result = []

    for chunk, vectors, mask in zip(chunks, token_embeddings, attention_masks):
        if len(vectors) != len(mask):
            raise ValueError("Each chunk's token_embeddings and attention_masks must have the same length.")

        dim = len(vectors[0]) if len(vectors) > 0 else 0
        weighted_sum = [0.0] * dim
        mask_sum = 0.0

        for vec, m in zip(vectors, mask):
            if m != 0:
                weight = float(m)
                mask_sum += weight
                for d in range(dim):
                    weighted_sum[d] += weight * float(vec[d])

        if mask_sum > 0.0:
            mean_vec = [val / mask_sum for val in weighted_sum]
        else:
            mean_vec = [0.0] * dim

        norm = math.sqrt(sum(val * val for val in mean_vec))
        if norm > 0.0:
            embedding = [val / norm for val in mean_vec]
        else:
            embedding = [0.0] * dim

        chunk_copy = chunk.copy()
        chunk_copy["embedding"] = embedding
        result.append(chunk_copy)

    return result
