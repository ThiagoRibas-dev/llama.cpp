if(NOT DEFINED GENERATOR OR NOT DEFINED MODEL OR NOT DEFINED OUT_DIR)
    message(FATAL_ERROR "GENERATOR, MODEL and OUT_DIR are required")
endif()
file(MAKE_DIRECTORY "${OUT_DIR}")
file(WRITE "${OUT_DIR}/positive.txt" "bright clear answer\nbrief useful answer\n")
file(WRITE "${OUT_DIR}/negative.txt" "muted vague reply\nwordy unclear reply\n")
foreach(method IN ITEMS mean pca)
    file(REMOVE "${OUT_DIR}/${method}.gguf")
    execute_process(
        COMMAND "${GENERATOR}" --model "${MODEL}"
            --positive-file "${OUT_DIR}/positive.txt"
            --negative-file "${OUT_DIR}/negative.txt"
            --output "${OUT_DIR}/${method}.gguf"
            --method "${method}" --pca-iter 20 --pca-batch 10
            --threads 2 --ctx-size 128 --batch-size 128 --ubatch-size 128
            --n-gpu-layers 0 --fit off
        RESULT_VARIABLE result
        OUTPUT_VARIABLE stdout
        ERROR_VARIABLE stderr
    )
    if(NOT "${result}" STREQUAL "0" OR NOT EXISTS "${OUT_DIR}/${method}.gguf")
        message(FATAL_ERROR "${method} generation failed (${result}):\n${stdout}\n${stderr}")
    endif()
    message(STATUS "Generated ${method} control vector")
endforeach()

# A pair that cannot fit into one microbatch must fail without producing a vector.
file(WRITE "${OUT_DIR}/long-positive.txt" "abcdefghijklmnopqrstuvwxabcdefghijklmnopqrstuvwxabcdefghijklmnopqrstuvwx\n")
file(WRITE "${OUT_DIR}/long-negative.txt" "zyxwvutsrqponmlkjihgfedczyxwvutsrqponmlkjihgfedczyxwvutsrqponmlkjihgfedc\n")
file(REMOVE "${OUT_DIR}/too-long.gguf")
execute_process(
    COMMAND "${GENERATOR}" --model "${MODEL}"
        --positive-file "${OUT_DIR}/long-positive.txt"
        --negative-file "${OUT_DIR}/long-negative.txt"
        --output "${OUT_DIR}/too-long.gguf" --method mean
        --threads 2 --ctx-size 128 --batch-size 128 --ubatch-size 4
        --n-gpu-layers 0 --fit off
    RESULT_VARIABLE long_result OUTPUT_VARIABLE long_output ERROR_VARIABLE long_error
)
if("${long_result}" STREQUAL "0" OR EXISTS "${OUT_DIR}/too-long.gguf" OR
        NOT "${long_error}" MATCHES "must each fit the full pair")
    message(FATAL_ERROR "Oversized microbatch check failed: ${long_result}\n${long_output}\n${long_error}")
endif()

# Mismatched pair files must fail without writing an output.
file(WRITE "${OUT_DIR}/negative-short.txt" "one line\n")
file(REMOVE "${OUT_DIR}/invalid.gguf")
execute_process(
    COMMAND "${GENERATOR}" --model "${MODEL}"
        --positive-file "${OUT_DIR}/positive.txt"
        --negative-file "${OUT_DIR}/negative-short.txt"
        --output "${OUT_DIR}/invalid.gguf"
        --method mean --threads 2 --ctx-size 128 --batch-size 128 --ubatch-size 128
        --n-gpu-layers 0 --fit off
    RESULT_VARIABLE bad_result
    OUTPUT_QUIET ERROR_QUIET
)
if("${bad_result}" STREQUAL "0" OR EXISTS "${OUT_DIR}/invalid.gguf")
    message(FATAL_ERROR "Mismatched input files did not fail safely")
endif()
