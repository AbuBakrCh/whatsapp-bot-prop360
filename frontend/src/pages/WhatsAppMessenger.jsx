import React, { useEffect, useState, useRef } from 'react'
import { io } from 'socket.io-client'
import { Link, Navigate } from 'react-router-dom'
import { getConversations, getChat, sendMessage } from '../api'
import ChatList from '../components/ChatList'
import ChatWindow from '../components/ChatWindow'
import { isMessengerEnabled } from '../config/messenger'
import { getToken } from '../auth/token'

const SOCKET_URL = import.meta.env.VITE_SOCKET_URL || 'http://127.0.0.1:8000'

export default function WhatsAppMessenger() {
  const [conversations, setConversations] = useState([])
  const [selected, setSelected] = useState(null)
  const [messages, setMessages] = useState([])
  const [loadingConversations, setLoadingConversations] = useState(true)
  const [loadingMessages, setLoadingMessages] = useState(false)
  const [page, setPage] = useState(1)
  const [hasMore, setHasMore] = useState(true)

  const socketRef = useRef(null)
  const selectedRef = useRef(null)

  useEffect(() => {
    selectedRef.current = selected
  }, [selected])

  useEffect(() => {
    loadConversations(true)

    const token = getToken()
    socketRef.current = io(SOCKET_URL, {
      transports: ['websocket'],
      auth: { token },
    })
    socketRef.current.on('connect', () => console.log('socket connected'))
    socketRef.current.on('connect_error', (err) =>
      console.error('socket connect_error', err?.message || err)
    )

    socketRef.current.on('new_message', (msg) => {
      if (msg.outgoingSender === 'admin') return

      setConversations(prev => {
        const existing = prev.find(c => c.clientNumber === msg.clientNumber)
        const others = prev.filter(c => c.clientNumber !== msg.clientNumber)

        return [{
          clientNumber: msg.clientNumber,
          lastMessage: msg.message,
          direction: msg.direction,
          outgoingSender: msg.outgoingSender,
          lastTimestamp: msg.timestamp,
          clientName: existing?.clientName || msg.clientNumber
        }, ...others]
      })

      if (selectedRef.current === msg.clientNumber) {
        setMessages(prev => [...prev, msg])
      }
    })

    return () => socketRef.current?.disconnect()
  }, [])

  async function loadConversations(reset = false) {
    if (!hasMore && !reset) return

    setLoadingConversations(true)
    try {
      const nextPage = reset ? 1 : page
      const data = await getConversations(nextPage, 20)

      setConversations(prev =>
        reset ? data.items : [...prev, ...data.items]
      )

      setHasMore(data.items.length === 20)
      setPage(nextPage + 1)
    } catch (e) {
      console.error(e)
    } finally {
      setLoadingConversations(false)
    }
  }

  async function openChat(clientNumber) {
    setSelected(clientNumber)
    setLoadingMessages(true)
    try {
      const res = await getChat(clientNumber)
      setMessages(res.messages || [])
    } catch (e) {
      console.error(e)
    } finally {
      setLoadingMessages(false)
    }
  }

  async function handleSend(text) {
    if (!selected || !text) return

    try {
      await sendMessage(selected, text)
      setMessages(prev => [...prev, {
        clientNumber: selected,
        message: text,
        direction: 'outgoing',
        outgoingSender: 'admin',
        timestamp: new Date().toISOString()
      }])
    } catch (e) {
      console.error(e)
      alert('Failed to send message')
    }
  }

  if (!isMessengerEnabled()) {
    return <Navigate to="/" replace />
  }

  return (
    <div className="h-screen flex flex-col">
      <div className="h-[70px] px-4 bg-white border-b sticky top-0 z-30 flex justify-between items-center shadow-sm">
        <h1 className="text-lg font-semibold text-green-600">
          Kostas' Dashboard
        </h1>

        <div className="flex items-center gap-3">
          <Link
            to="/"
            className="px-3 py-1.5 bg-gray-100 hover:bg-gray-200 text-gray-700 rounded-md text-sm font-medium transition"
          >
            Home
          </Link>
          <Link
            to="/utilities"
            className="px-3 py-1.5 bg-gray-100 hover:bg-gray-200 text-gray-700 rounded-md text-sm font-medium transition"
          >
            Utilities
          </Link>
          <Link
            to="/important-links"
            className="px-3 py-1.5 bg-gray-100 hover:bg-gray-200 text-gray-700 rounded-md text-sm font-medium transition"
          >
            Important links
          </Link>
          <Link
            to="/spitogatos"
            className="px-3 py-1.5 bg-gray-100 hover:bg-gray-200 text-gray-700 rounded-md text-sm font-medium transition"
          >
            Spitogatos
          </Link>
          <Link
            to="/ledger"
            className="px-3 py-1.5 bg-gray-100 hover:bg-gray-200 text-gray-700 rounded-md text-sm font-medium transition"
          >
            Our Ledger (Solomon)
          </Link>
          <Link
            to="/my-ledger"
            className="px-3 py-1.5 bg-gray-100 hover:bg-gray-200 text-gray-700 rounded-md text-sm font-medium transition"
          >
            Client's Ledger
          </Link>
          <Link
            to="/groups"
            className="px-3 py-1.5 bg-gray-100 hover:bg-gray-200 text-gray-700 rounded-md text-sm font-medium transition"
          >
            Groups
          </Link>

          <span className="text-xs text-gray-400">
            v{__APP_VERSION__}
          </span>
        </div>
      </div>

      <div className="flex flex-1 h-full">
        <div className="w-1/3 bg-green-50 border-r border-green-200 flex flex-col h-full">
          <ChatList
            conversations={conversations}
            selected={selected}
            onSelect={openChat}
            onLoadMore={loadConversations}
            loading={loadingConversations}
            hasMore={hasMore}
            page={page}
          />
        </div>

        <div className="flex-1 bg-white">
          {loadingMessages ? (
            <div className="flex items-center justify-center h-full text-gray-400">
              Loading messages…
            </div>
          ) : (
            <ChatWindow
              selected={selected}
              selectedChat={conversations.find(c => c.clientNumber === selected)}
              messages={messages}
              onSend={handleSend}
              onDetailsUpdated={() => loadConversations(true)}
            />
          )}
        </div>
      </div>
    </div>
  )
}
