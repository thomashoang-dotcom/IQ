"""Local inference contracts with fake framework objects; no model download/GPU."""
import contextlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from utility_compare import local_llm


def artifacts(directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    for name,value in {'config.json':{'model_type':'qwen3'},'tokenizer_config.json':{},'tokenizer.json':{}}.items():
        (directory/name).write_text(json.dumps(value))
    (directory/'model.safetensors').write_bytes(b'fake-weight-artifact-not-a-real-model')


class FakeTensor:
    def __init__(self,count):self.shape=(count,)


class FakeBatch(dict):
    def __init__(self,count):super().__init__(input_ids=SimpleNamespace(shape=(1,count)))
    def to(self,device):self.device=device;return self


class FakeGenerated:
    def __getitem__(self,key):return FakeTensor(4)


def fake_framework(cuda=True,text='Which complete record do you prefer, T1 or T2?'):
    tokenizer=MagicMock()
    tokenizer.eos_token_id=7
    tokenizer.apply_chat_template.return_value='rendered chat'
    tokenizer.return_value=FakeBatch(11)
    tokenizer.decode.return_value=text
    model=MagicMock()
    model.device='cuda:0';model.hf_device_map={'':'cuda:0'}
    model.generate.return_value=FakeGenerated()
    torch=SimpleNamespace(bfloat16='bfloat16',float16='float16',inference_mode=contextlib.nullcontext,
        cuda=SimpleNamespace(is_available=lambda:cuda,is_bf16_supported=lambda:True,
            get_device_name=lambda n:'Mock L4',get_device_properties=lambda n:SimpleNamespace(total_memory=24*1024**3)))
    loader=MagicMock(return_value=model);tokenizer_loader=MagicMock(return_value=tokenizer)
    config=MagicMock(side_effect=lambda **kwargs:kwargs)
    transformers=SimpleNamespace(AutoModelForCausalLM=SimpleNamespace(from_pretrained=loader),
        AutoTokenizer=SimpleNamespace(from_pretrained=tokenizer_loader),BitsAndBytesConfig=config)
    return {'torch':torch,'transformers':transformers},tokenizer,model,loader,tokenizer_loader,config


class LocalLLMTests(unittest.TestCase):
    def setUp(self):
        local_llm._MODELS.clear();local_llm._MODEL_PROVENANCE.clear();local_llm._STATS.clear();local_llm._LAST_PROVENANCE.clear()
        self.env=patch.dict(os.environ,{'UTILITY_LOCAL_MODEL_DIR':'','UTILITY_LOCAL_LOAD_4BIT':'1',
                                       'UTILITY_LOCAL_MAX_INPUT_TOKENS':'4096'})
        self.env.start();self.addCleanup(self.env.stop)

    def test_download_pins_revision_and_reuses_complete_directory_without_network(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'Qwen3-8B'
            info=MagicMock(return_value=SimpleNamespace(sha=local_llm.DEFAULT_LOCAL_REVISION))
            snapshot=MagicMock(side_effect=lambda **kwargs:artifacts(kwargs['local_dir']))
            with patch.dict(sys.modules,{'huggingface_hub':SimpleNamespace(model_info=info,snapshot_download=snapshot)}):
                actual=local_llm.download_model(download_dir=path)
            self.assertEqual(actual,path.resolve())
            snapshot.assert_called_once()
            self.assertEqual(snapshot.call_args.kwargs['revision'],local_llm.DEFAULT_LOCAL_REVISION)
            self.assertFalse(snapshot.call_args.kwargs['token'])
            self.assertIn('*.jinja',snapshot.call_args.kwargs['allow_patterns'])
            manifest=json.loads((path/local_llm.MANIFEST_NAME).read_text())
            self.assertTrue(manifest['complete']);self.assertFalse(manifest['weights_loaded'])
            self.assertEqual(manifest['license'],'Apache-2.0')
            with patch.dict(sys.modules,{'huggingface_hub':None}):
                self.assertEqual(local_llm.download_model(download_dir=path),path.resolve())
            # Altering a recorded artifact prevents an unverified offline reuse.
            (path/'config.json').write_text('{}')
            self.assertIsNone(local_llm._verified_manifest(path,local_llm.DEFAULT_LOCAL_MODEL,local_llm.DEFAULT_LOCAL_REVISION))

    def test_download_rejects_invalid_model_id_and_incomplete_artifacts(self):
        with self.assertRaises(ValueError):local_llm.download_model('https://host/model',download_dir='unused')
        with tempfile.TemporaryDirectory() as temporary:
            artifacts(temporary);(Path(temporary)/'model.safetensors').unlink()
            with self.assertRaisesRegex(local_llm.LocalModelError,'incomplete'):
                local_llm._check_artifacts(Path(temporary))
            (Path(temporary)/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'weight':'../outside'}}))
            with self.assertRaisesRegex(local_llm.LocalModelError,'outside'):
                local_llm._check_artifacts(Path(temporary))

    def test_snapshot_identity_cannot_overlay_a_different_or_unknown_download(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary);artifacts(path)
            original=(path/'config.json').read_bytes()
            with self.assertRaisesRegex(local_llm.LocalModelError,'nonempty'):
                local_llm.download_model(download_dir=path)
            self.assertEqual((path/'config.json').read_bytes(),original)
            (path/local_llm.MANIFEST_NAME).write_text(json.dumps({'complete':True,'model_id':local_llm.DEFAULT_LOCAL_MODEL,
                'revision':'a'*40,'requested_revision':'a'*40,'files':{}}))
            with self.assertRaisesRegex(local_llm.LocalModelError,'different model/revision'):
                local_llm.download_model(download_dir=path)
            (path/local_llm.MANIFEST_NAME).write_text('{broken')
            with self.assertRaisesRegex(local_llm.LocalModelError,'malformed'):
                local_llm.download_model(download_dir=path)
            self.assertEqual((path/'config.json').read_bytes(),original)

    def test_interrupted_snapshot_resumes_only_the_same_immutable_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'model';info=MagicMock(return_value=SimpleNamespace(sha=local_llm.DEFAULT_LOCAL_REVISION))
            snapshot=MagicMock(side_effect=OSError('interrupted download'))
            hub=SimpleNamespace(model_info=info,snapshot_download=snapshot)
            with patch.dict(sys.modules,{'huggingface_hub':hub}):
                with self.assertRaisesRegex(local_llm.LocalModelError,'download failed'):
                    local_llm.download_model(download_dir=path)
                self.assertTrue((path/local_llm.DOWNLOAD_STATE_NAME).is_file())
                with self.assertRaisesRegex(local_llm.LocalModelError,'different model/revision'):
                    local_llm.download_model(download_dir=path,revision='a'*40)
                snapshot.side_effect=lambda **kwargs:artifacts(kwargs['local_dir'])
                local_llm.download_model(download_dir=path)
            self.assertEqual(info.call_count,1)
            self.assertTrue(json.loads((path/local_llm.MANIFEST_NAME).read_text())['complete'])

    def test_model_loads_once_offline_in_nf4_and_disables_thinking(self):
        with tempfile.TemporaryDirectory() as temporary:
            artifacts(temporary);modules,tokenizer,model,loader,tokenizer_loader,config=fake_framework()
            with patch.dict(sys.modules,modules):
                first=local_llm.generate_text('Choose neutrally',temporary,max_new_tokens=64)
                second=local_llm.generate_text('Choose again',temporary,max_new_tokens=32)
            self.assertEqual(first,second);loader.assert_called_once();tokenizer_loader.assert_called_once()
            kwargs=loader.call_args.kwargs
            self.assertTrue(kwargs['local_files_only']);self.assertFalse(kwargs['trust_remote_code'])
            self.assertEqual(kwargs['quantization_config']['bnb_4bit_quant_type'],'nf4')
            self.assertTrue(kwargs['quantization_config']['bnb_4bit_use_double_quant'])
            self.assertFalse(tokenizer.apply_chat_template.call_args.kwargs['enable_thinking'])
            self.assertFalse(model.generate.call_args.kwargs['do_sample'])
            self.assertEqual(local_llm.stats()['model_loads'],1)
            self.assertEqual(local_llm.stats()['generation_calls'],2)
            self.assertEqual(local_llm.provenance()['hosted_inference_calls'],0)
            self.assertEqual(local_llm.provenance()['max_input_tokens'],4096)
            self.assertEqual(local_llm.provenance()['max_output_tokens'],512)

    def test_no_gpu_is_clear_and_weights_are_not_loaded(self):
        with tempfile.TemporaryDirectory() as temporary:
            artifacts(temporary);modules,_,_,loader,tokenizer_loader,_=fake_framework(cuda=False)
            with patch.dict(sys.modules,modules),self.assertRaisesRegex(local_llm.LocalModelError,'CUDA GPU'):
                local_llm.generate_text('prompt',temporary)
            loader.assert_not_called();tokenizer_loader.assert_not_called()

    def test_available_cuda_does_not_allow_silent_cpu_model_placement(self):
        with tempfile.TemporaryDirectory() as temporary:
            artifacts(temporary);modules,_,model,*_=fake_framework()
            model.device='cpu';model.hf_device_map={}
            with patch.dict(sys.modules,modules),self.assertRaisesRegex(local_llm.LocalModelError,'offloaded'):
                local_llm.generate_text('prompt',temporary)

    def test_cache_identity_tracks_artifacts_and_restores_the_matching_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            first=Path(temporary)/'first';second=Path(temporary)/'second';artifacts(first);artifacts(second)
            modules,_,_,loader,*_=fake_framework()
            with patch.dict(sys.modules,modules):
                local_llm.generate_text('prompt',first)
                local_llm.generate_text('prompt',second)
                local_llm.generate_text('prompt',first)
                self.assertEqual(local_llm.provenance()['model_directory'],str(first.resolve()))
                self.assertEqual(local_llm.provenance()['model_id'],'local-model-unverified')
                self.assertEqual(loader.call_count,2)
                (first/'config.json').write_text('{"model_type":"qwen3","test_revision":2}')
                local_llm.generate_text('prompt',first)
            self.assertEqual(loader.call_count,3)

    def test_long_prompt_is_rejected_without_silent_evidence_truncation(self):
        with tempfile.TemporaryDirectory() as temporary:
            artifacts(temporary);modules,tokenizer,model,*_=fake_framework()
            tokenizer.return_value=FakeBatch(4097)
            with patch.dict(sys.modules,modules),self.assertRaisesRegex(local_llm.LocalModelError,'reduce context'):
                local_llm.generate_text('prompt',temporary)
            model.generate.assert_not_called()

    def test_input_and_output_together_respect_model_context_limit(self):
        with tempfile.TemporaryDirectory() as temporary:
            artifacts(temporary);modules,_,model,*_=fake_framework()
            model.config=SimpleNamespace(max_position_embeddings=100)
            with patch.dict(sys.modules,modules),self.assertRaisesRegex(local_llm.LocalModelError,'context limit'):
                local_llm.generate_text('prompt',temporary,max_new_tokens=100)
            model.generate.assert_not_called()

    def test_json_uses_one_bounded_repair_and_no_hosted_provider(self):
        schema={'type':'object','properties':{'index':{'type':'integer'}},'required':['index']}
        with patch.object(local_llm,'generate_text',side_effect=['```json\n{"index":true}\n```','<think>hidden</think>\n{"index":2}']) as generate,patch('utility_compare.gemini._request',side_effect=AssertionError('hosted inference forbidden')):
            value=local_llm.generate_json('choose',schema,'local-model')
        self.assertEqual(value,{'index':2});self.assertEqual(generate.call_count,2)
        self.assertEqual(local_llm.stats()['json_repairs'],1)
        with patch.object(local_llm,'generate_text',return_value='not JSON') as generate:
            with self.assertRaisesRegex(local_llm.LocalModelError,'one bounded repair'):
                local_llm.generate_json('choose',schema,'local-model')
        self.assertEqual(generate.call_count,2)

    def test_bounded_output_and_missing_path_are_explicit(self):
        for value in (0,513,True):
            with self.assertRaises(ValueError):local_llm.generate_text('prompt',max_new_tokens=value)
        with self.assertRaisesRegex(local_llm.LocalModelError,'Download the model first'):
            local_llm.generate_text('prompt')
        with self.assertRaisesRegex(local_llm.LocalModelError,'incomplete thinking'):
            local_llm._strip_thinking('<think>unfinished')


if __name__=='__main__':unittest.main()
