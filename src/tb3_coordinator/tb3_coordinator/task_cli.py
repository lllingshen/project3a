"""Terminal request/answer/cancel client, with explicit task ownership."""
import argparse
import json
import time
from uuid import uuid4

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy
from std_msgs.msg import String


def main(args=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',nargs='?',help='new request text; omit to attach to current session')
    parser.add_argument('--task-id',default=None)
    parser.add_argument('--timeout',type=float,default=460.)
    options=parser.parse_args(args)
    rclpy.init(args=[])
    node=Node('semantic_task_cli_'+uuid4().hex[:8])
    pub=node.create_publisher(String,'/semantic_tasks/control',10)
    state={}
    seen=set()
    def receive(msg):
        try:
            event=json.loads(msg.data)
            if options.task_id and event.get('task_id')!=options.task_id:
                return
            state.update(event)
            encoded=json.dumps(event,sort_keys=True)
            if encoded not in seen:
                print(json.dumps(event,ensure_ascii=False,indent=2),flush=True)
                seen.add(encoded)
        except ValueError:
            return
    node.create_subscription(String,'/semantic_tasks/events',receive,
        QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL))
    pending=None
    if options.command:
        options.task_id=options.task_id or uuid4().hex
        pending=dict(action='request',task_id=options.task_id,task_revision=0,text=options.command)
    print('Type a displayed candidate ID to answer. Type cancel to stop the current task. Ctrl-C exits this client.',flush=True)
    import select,sys
    start=time.monotonic()
    last_send=0.
    try:
        while rclpy.ok() and time.monotonic()-start<options.timeout:
            rclpy.spin_once(node,timeout_sec=.1)
            if pending and pub.get_subscription_count() and time.monotonic()-last_send>2.:
                pub.publish(String(data=json.dumps(pending)))
                last_send=time.monotonic()
            if pending and state.get('task_id')==pending['task_id']:
                pending=None
            if state.get('event')=='terminal':
                break
            if select.select([sys.stdin],[],[],0)[0]:
                text=sys.stdin.readline().strip()
                if not text:
                    continue
                item=dict(task_id=state.get('task_id'),task_revision=state.get('task_revision'))
                if text.lower()=='cancel':
                    item['action']='cancel'
                elif state.get('state')=='ASK' and state.get('question'):
                    item.update(action='answer',question_id=state['question']['question_id'],candidate_id=text)
                else:
                    print('No active question. Use cancel or wait for a question.',flush=True)
                    continue
                pub.publish(String(data=json.dumps(item)))
    except KeyboardInterrupt:
        print('Client closed. Use a new attached client to cancel an active task.',flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__=='__main__':
    main()
