"""
evaluate_prompts = {
'wmany_pipe99': ["many  pipes"],
'wsome_pipe99': ["some pipes"],
'wlittle_pipe99': ["little pipes"],
'wno_pipe99': ["no pipes"],
'zmany_pipe99': ["some coins, many pipes, some blocks, some enemies, low elevation"],
'zsome_pipe99': ["some coins, some pipes, some blocks, some enemies, low elevation"],
'zlittle_pipe99': ["some coins, little pipes, some blocks, some enemies, low elevation"],
'zno_pipe99': ["some coins, no pipes, some blocks, some enemies, low elevation"],
}

evaluate_prompts1 = {
'many_block_lo99': ["some coins, some pipes, many blocks, some enemies, low elevation"],
'many_block_hi99': ["some coins, some pipes, many blocks, some enemies, high elevation"],
'little_block_lo99': ["some coins, some pipes, little blocks, some enemies, low elevation"],
'little_block_hi99': ["some coins, some pipes, little blocks, some enemies, high elevation"],
}

evaluate_prompts2 = {
'some_block_lo99': ["some coins, some pipes, some blocks, some enemies, low elevation"],
'some_block_hi99': ["some coins, some pipes, some blocks, some enemies, high elevation"],
}


evaluate_prompts3 = {
'ig-some_block_lo99': ["some blocks, low elevation"],
'ig-some_block_hi99': ["some blocks, high elevation"],
'ig-many_block_lo99': ["many blocks, low elevation"],
'ig-many_block_hi99': ["many blocks, high elevation"],
}

evaluate_prompts3 = {
'miss_block99': ["some coins, some pipes, some enemies"],
}

"""
E1_coin_only = {
  "coin_no":    ["no coins, some pipes, some blocks, some enemies, low elevation"],
  "coin_little":["little coins, some pipes, some blocks, some enemies, low elevation"],
  "coin_some":  ["some coins, some pipes, some blocks, some enemies, low elevation"],
  "coin_many":  ["many coins, some pipes, some blocks, some enemies, low elevation"],

  # 加兩個：把其它都壓到最小，測 coin 是否仍會亂
  "coin_many_min_others": ["many coins, no pipes, little blocks, no enemies, low elevation"],
  "coin_no_max_others":   ["no coins, many pipes, many blocks, many enemies, high elevation"],
}

E2_no_coin_sweep = {
  "no_coin_pipes":   ["no coins, many pipes, some blocks, some enemies, low elevation"],
  "no_coin_blocks":  ["no coins, some pipes, many blocks, some enemies, low elevation"],
  "no_coin_enemies": ["no coins, some pipes, some blocks, many enemies, low elevation"],
  "no_coin_elev":    ["no coins, some pipes, some blocks, some enemies, high elevation"],
}

E3_pairwise = {
  # coin vs pipe
  "coin_pipe_hi_hi": ["many coins, many pipes, little blocks, no enemies, low elevation"],
  "coin_pipe_hi_lo": ["many coins, no pipes, little blocks, no enemies, low elevation"],

  # coin vs block
  "coin_block_hi_hi":["many coins, some pipes, many blocks, no enemies, low elevation"],
  "coin_block_hi_lo":["many coins, some pipes, little blocks, no enemies, low elevation"],

  # coin vs enemy
  "coin_enemy_hi_hi":["many coins, no pipes, little blocks, many enemies, low elevation"],
  "coin_enemy_hi_lo":["many coins, no pipes, little blocks, no enemies, low elevation"],
  "coin_nenemy_pipe_hi_lo":["some coins, some pipes, many blocks, no enemies, low elevation"],
  "coin_nenemy_pipe_low_lo":["some coins, some pipes, many blocks, no enemies, high elevation"],
}

evaluate_prompts = {}
evaluate_prompts.update(E1_coin_only)
evaluate_prompts.update(E2_no_coin_sweep)
evaluate_prompts.update(E3_pairwise)


"""
evaluate_prompts = {
'many_coin99': ["many coins, some pipes, some blocks,some enemies, low elevation"],
'some_coin99': ["some coins, some pipes, some blocks,some enemies, low elevation"],
'no_coin99': ["no coins, some pipes, some blocks,some enemies, low elevation"],
}

evaluate_prompts = {
'many_pipe99': ["many pipes, some blocks,some enemies, low elevation"],
'some_pipe99': ["some pipes, some blocks,some enemies, low elevation"],
'no_pipe99': ["no pipes, some blocks,some enemies, low elevation"],
}
"""

"""    
'4_no_pipe': ["no pipes"],
'4_some_pipe': ["some pipes"],
'4_many_pipe': ["many pipes"],
'4_no_block': ["no blocks"],
'4_some_block': ["some blocks"],
'4_many_block': ["many blocks"],
'4_no_enemy': ["no enemies"],
'4_some_enemy': ["some enemies"],
'4_many_enemy': ["many enemies"],

"""