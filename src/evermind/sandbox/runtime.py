"""A new Wasmtime store per job. No WASI, host imports, persistent guest state or shell."""

import re
from collections.abc import Iterator
from contextlib import contextmanager

import wasmtime as wasm

MAX_WAT = 8192
MAX_MODULE = 8192
MAX_ARGS = 16
MAX_RESULTS = 4
FUEL = 100_000
MEMORY_BYTES = 65_536


def _engine() -> wasm.Engine:
    config = wasm.Config()
    config.consume_fuel = True
    config.wasm_memory64 = False
    config.wasm_multi_memory = False
    config.wasm_threads = False
    config.wasm_gc = False
    config.wasm_exceptions = False
    config.wasm_stack_switching = False
    config.wasm_function_references = False
    config.wasm_relaxed_simd = False
    config.wasm_simd = False
    config.memory_reservation = MEMORY_BYTES
    config.memory_reservation_for_growth = 0
    config.max_wasm_stack = 128 * 1024
    config.parallel_compilation = False
    return wasm.Engine(config)


def _binary(program: str) -> bytes:
    if not isinstance(program, str) or len(program.encode()) > MAX_WAT:
        raise ValueError("需要最多 8 KiB 的 WAT 文本")
    try:
        return bytes(wasm.wat2wasm(program))
    except wasm.WasmtimeError:
        raise ValueError("无法解析 WAT 文本") from None


def _fits(value: int, kind: str) -> bool:
    if type(value) is not int or kind not in ("i32", "i64"):
        return False
    bound = 1 << (int(kind[1:]) - 1)
    return -bound <= value < bound


def _check_result(result: list[int], expected: list[str]) -> list[int]:
    if (
        not isinstance(result, list)
        or len(result) != len(expected)
        or not all(_fits(value, kind) for value, kind in zip(result, expected, strict=True))
    ):
        raise ValueError("计算结果与声明的整数签名不匹配")
    return result


@contextmanager
def _compiled(
    binary: bytes, args: list[int], function: str
) -> Iterator[tuple[wasm.Engine, wasm.Module, list[str]]]:
    if not binary.startswith(b"\x00asm") or len(binary) > MAX_MODULE:
        raise ValueError("需要最多 8 KiB 的 WebAssembly 二进制模块")
    if not isinstance(function, str) or not re.fullmatch("[A-Za-z_][A-Za-z0-9_]{0,47}", function):
        raise ValueError("函数名格式错误")
    if not isinstance(args, list) or len(args) > MAX_ARGS or any(not _fits(x, "i64") for x in args):
        raise ValueError("最多允许 16 个整数参数")
    try:
        with _engine() as engine, wasm.Module(engine, binary) as module:
            if module.imports:
                raise ValueError("禁止导入宿主功能")
            exports = module.exports
            if len(exports) != 1 or exports[0].name != function:
                raise ValueError("模块只能导出指定函数")
            signature = exports[0].type
            if not isinstance(signature, wasm.FuncType):
                raise ValueError("只允许调用函数")
            params = [str(t) for t in signature.params]
            results = [str(t) for t in signature.results]
            if len(args) != len(params) or not all(
                _fits(x, t) for x, t in zip(args, params, strict=True)
            ):
                raise ValueError("参数须与声明的有符号整数匹配")
            if not 1 <= len(results) <= MAX_RESULTS or set(results) - {"i32", "i64"}:
                raise ValueError("函数应返回 1 至 4 个整数")
            yield engine, module, results
    except (wasm.Trap, wasm.WasmtimeError):
        raise ValueError("计算中止，模块无效、资源不足或运行陷阱") from None


def _execute(binary: bytes, args: list[int], function: str) -> list[int]:
    with (
        _compiled(binary, args, function) as (engine, module, results),
        wasm.Store(engine) as store,
    ):
        store.set_limits(
            memory_size=MEMORY_BYTES, table_elements=0, instances=1, tables=0, memories=1
        )
        store.set_fuel(FUEL)
        instance = wasm.Instance(store, module, [])
        output = instance.exports(store)[function](store, *args)
        return _check_result(output if isinstance(output, list) else [output], results)


def run_local(program: str, args: list[int], *, function: str = "run") -> list[int]:
    """Execute one explicitly selected integer function locally without any imports."""
    return _execute(_binary(program), args, function)
