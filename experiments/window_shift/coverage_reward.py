"""在验证集选新增完整覆盖奖励，再固定系数复核 test-dev。"""

from experiments.window_shift.heat_ablation import run


def main():
    rewards = {'bonus_0.5': 0.5, 'bonus_1': 1.0, 'bonus_2': 2.0}
    validation = run('val', None, rewards=rewards)

    # 以两份权重合计净少漏为准，同分时保留较小的奖励系数。
    def net_gain(arm):
        return sum(seed['arms'][arm]['vs_full_p2']['net'] for seed in validation['seeds'])

    selected = max(rewards, key=net_gain)
    print('验证集选定', selected, flush=True)
    run('test', None, rewards={selected: rewards[selected]})


if __name__ == '__main__':
    main()
