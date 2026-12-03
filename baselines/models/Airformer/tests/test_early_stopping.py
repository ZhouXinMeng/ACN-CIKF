from Airformer.core.logger import EarlyStopping


def _run(values, patience=3):
    stopper = EarlyStopping(patience=patience, min_delta=0.0)
    stopped_epoch = None
    saved = []
    for epoch, value in enumerate(values, start=1):
        if stopper.step(value, epoch):
            saved.append(epoch)
        if stopper.stopped:
            stopped_epoch = epoch
            break
    return stopper, stopped_epoch, saved


def test_pretrain_early_stopping_sequence():
    stopper, stopped_epoch, saved = _run([10.0, 9.0, 9.1, 9.2, 9.3], patience=3)
    assert stopper.best_epoch == 2
    assert stopped_epoch == 5
    assert saved[-1] == 2


def test_finetune_early_stopping_sequence():
    stopper, stopped_epoch, saved = _run([10.0, 9.0, 9.1, 9.2, 9.3], patience=3)
    assert stopper.best_epoch == 2
    assert stopped_epoch == 5
    assert saved[-1] == 2

