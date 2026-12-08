from qwen4_pixel.scorer_transition import terminated


def test_terminal_receipt_and_process_exit_are_both_required(tmp_path):
    process = tmp_path / '123'
    process.mkdir()
    cmd = ['python', 'run.py', '--role', 'scorer']
    (process / 'cmdline').write_bytes('\0'.join(cmd).encode() + b'\0')
    life = {'status': 'running', 'child_pid': 123, 'command': ['env', 'CUDA_VISIBLE_DEVICES=', *cmd]}
    assert not terminated(life, tmp_path)
    life.update(status='failed', exit_code=130)
    assert not terminated(life, tmp_path)
    (process / 'cmdline').unlink()
    assert terminated(life, tmp_path)


def test_reused_pid_does_not_block_an_already_terminated_scorer(tmp_path):
    process = tmp_path / '123'
    process.mkdir()
    (process / 'cmdline').write_bytes(b'python\0unrelated.py\0')
    life = {'status': 'complete', 'exit_code': 0, 'child_pid': 123,
            'command': ['python', 'run.py']}
    assert terminated(life, tmp_path)
